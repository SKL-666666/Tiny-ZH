# SSH / 远程接入万无一失手册

> 2026-11-21 从实战中总结 | 覆盖 AI Studio、ModelScope、AutoDL 三类平台
> **核心结论：不要指望 SSH。平台给不给 SSH 不由你决定，但"能执行命令"一定可以自己造出来。**

---

## 零、先判断平台给什么（30 秒决策树）

```
平台有没有 sudo？
├─ 有 → tailscale userspace + --ssh 可用（最省事）
└─ 无 → 放弃 Tailscale SSH，走「反向命令通道」（本文方案 B）

平台有没有公网 IP / 端口映射？
├─ 有 → 直接 ssh root@IP
└─ 无 → 只能走内网穿透（tailscale / frp / cloudflare tunnel）
```

### 三类平台的实测结论

| 平台 | sudo | 公网IP | SSH 可用性 | 推荐方案 |
|---|---|---|---|---|
| **百度 AI Studio** | ❌ 无（uid=1000） | ❌ | ❌ Tailscale `--ssh` 需要 root | **方案 B（Python agent）** |
| 阿里 PAI / AutoDL | ✅ 有 | ✅ 有 | ✅ 原生 SSH | 原生，或用方案 A |
| ModelScope 创空间 | 部分 | ❌ | 不稳定 | 方案 B |

---

## 一、方案 B：反向命令通道（无 sudo 也能用，推荐）

**原理**：容器内跑一个 Python socket 服务监听端口，本机通过 tailscale 内网 IP 直连它，发 JSON 命令、收执行结果。

**为什么能通**：tailscale userspace 模式**无法接管默认路由**（不建 TUN 设备），但它能建立点对点连接。所以：
- ❌ 不能 `ssh root@100.x.x.x:22`（ssh 走的是系统 TCP，userspace 不劫持）
- ❌ 不能直接用容器里的 22 端口
- ✅ **能直连容器上的任意监听端口**（tailscale 的 socket 会转发）

**这是今天验证过的关键点**：`Test-NetConnection 100.115.90.77:2222` → `TcpTestSucceeded = True`

### 1.1 容器侧：装 tailscale

```bash
%%bash
set -e
cd /home/aistudio/work
VER=1.104.7; DIR=tailscale_${VER}_amd64
URL="https://pkgs.tailscale.com/stable/tailscale_${VER}_amd64.tgz"

if [ ! -x $DIR/tailscale ]; then
  # 先试单流；失败转 32 路分段（单连接只有 89KB/s）
  curl -fsSL --connect-timeout 10 --max-time 300 -o ts.tgz "$URL" || {
    SIZE=$(curl -fsSLI "$URL" | grep -i '^content-length:' | tail -1 | tr -d '\r' | awk '{print $2}')
    CHUNK=$(( (SIZE+31)/32 )); rm -f pt_*.bin
    for i in $(seq 0 31); do
      a=$((i*CHUNK)); b=$((a+CHUNK-1)); [ $b -ge $SIZE ] && b=$((SIZE-1))
      curl -fsSL --connect-timeout 8 --max-time 300 --retry 5 --range "$a-$b" -o pt_$i.bin "$URL" >/dev/null 2>&1 &
    done
    wait; cat $(for i in $(seq 0 31); do echo pt_$i.bin; done) > ts.tgz; rm -f pt_*.bin
  }
  tar xzf ts.tgz
fi
ls -l $DIR/tailscale && echo OK
```

### 1.2 容器侧：起 daemon（非 root 必须显式给 state/socket）

```bash
%%bash
cd /home/aistudio/work/tailscale_1.104.7_amd64
pkill -f tailscaled; sleep 2
B=/home/aistudio/work/ts
mkdir -p $B
nohup ./tailscaled --tun=userspace-networking \
  --state=$B/tailscaled.state \
  --socket=$B/tailscaled.sock \
  --socks5-server=localhost:1055 > $B/tsd.log 2>&1 &
sleep 8
pgrep -a tailscaled || { echo "daemon没起"; tail -10 $B/tsd.log; }
```

**`--state` 和 `--socket` 不能省**。非 root 用户没有权限写 `/var/run/tailscale/`，CLI 默认去找那个路径，会报 `failed to connect to local tailscaled`。

### 1.3 容器侧：登录（两种方式）

**方式 1：浏览器链接（无需预先准备）**

```bash
./tailscale --socket=/home/aistudio/work/ts/tailscaled.sock up --hostname=NAME
```

会打印 `https://login.tailscale.com/a/xxxxxxxx`，在浏览器打开点确认即可。

**方式 2：authkey（可脚本化，无交互）**

```bash
./tailscale --socket=/home/aistudio/work/ts/tailscaled.sock \
  up --hostname=NAME --authkey=tskey-auth-xxxxxxxx
```

authkey 在 https://login.tailscale.com/admin/settings/keys 生成，勾选 **Reusable**。

> **注意：不要加 `--ssh`。** 非 root 时 `--ssh` 会返回 Success 但服务实际没起。
> 症状：`ssh` 报 `kex_exchange_identification: Connection closed by remote host`。
> 这正是今天踩的坑 —— 排查了 3 轮才定位到是权限问题。

### 1.4 容器侧：部署命令 agent

```bash
%%bash
cd /home/aistudio/work
cat > agent.py <<'PYEOF'
import json, socket, subprocess, threading

PORT = 2222

def handle(conn):
    f = conn.makefile("rwb")
    while True:
        line = f.readline()
        if not line:
            break
        try:
            req = json.loads(line.decode())
        except Exception:
            break
        cmd = req.get("cmd", "")
        cwd = req.get("cwd") or "/home/aistudio/work"
        try:
            p = subprocess.run(["bash", "-lc", cmd], cwd=cwd,
                               capture_output=True, timeout=req.get("timeout", 7200))
            res = {"rc": p.returncode,
                   "out": (p.stdout + p.stderr).decode("utf-8", "replace")}
        except subprocess.TimeoutExpired:
            res = {"rc": 124, "out": "[TIMEOUT]"}
        except Exception as e:
            res = {"rc": 1, "out": f"{type(e).__name__}: {e}"}
        f.write((json.dumps(res) + "\n").encode())
        f.flush()
    conn.close()

def main():
    s = socket.socket()
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("0.0.0.0", PORT))
    s.listen(16)
    print(f"[agent] listening {PORT}", flush=True)
    while True:
        c, _ = s.accept()
        threading.Thread(target=handle, args=(c,), daemon=True).start()

main()
PYEOF
pkill -f "python.*agent.py"; sleep 1
nohup python3 agent.py > agent.log 2>&1 &
sleep 3
cat agent.log
```

**自检**（一定要做，否则不知道监听有没有起来）：

```bash
python3 - <<'PY'
import json, socket
s = socket.create_connection(("127.0.0.1", 2222), 10)
f = s.makefile("rwb")
f.write((json.dumps({"cmd": "whoami; hostname; pwd"}) + "\n").encode()); f.flush()
print(json.loads(f.readline().decode())["out"])
PY
```

### 1.5 本机侧：连通性测试

```powershell
$r = Test-NetConnection -ComputerName 100.x.x.x -Port 2222 -WarningAction SilentlyContinue
"TcpTestSucceeded = $($r.TcpTestSucceeded)"
```

`True` → 通道建立。`False` → 见本文第三节排错表。

### 1.6 本机侧：客户端

已实现在 `tools/tz.py`，用 `tools\push_code.py` 批量推文件。

```powershell
# 执行命令
python tools\tz.py "nvidia-smi"

# 上传并执行脚本（避免 PowerShell 引号地狱）
python tools\tz.py -f tools\_script.sh -t 600

# 传文件（分块）
python tools\tz.py --put local.py /home/aistudio/work/x.py

# 取文件（分块）
python tools\tz.py --get /path/remote.gguf "models\x.gguf"
```

---

## 二、方案 A：Tailscale SSH（有 sudo 时最省事）

```bash
sudo nohup ./tailscaled --tun=userspace-networking \
  --state=$B/state --socket=$B/sock > $B/tsd.log 2>&1 &
sudo ./tailscale --socket=$B/sock up --ssh --hostname=NAME --authkey=xxx
```

本机：

```powershell
ssh -o StrictHostKeyChecking=no aistudio@100.x.x.x
```

**三个不能省的**：
1. **`--ssh`** —— userspace 模式下只有 Tailscale SSH 能连进来
2. **`--authkey`** —— daemon 重启后必须重新登录
3. **给 `--socket`** —— 否则 CLI 找不到 daemon

---

## 三、排错速查表（今天全部踩过）

| 症状 | 根因 | 解法 |
|---|---|---|
| `kex_exchange_identification: Connection closed` | ① tailscale `--ssh` 在非 root 下没真跑起来 ② 服务端拒绝该用户 | 先 `id -u` 看是否 1000。是 → 换方案 B |
| `kex_exchange_identification: write: Connection timed out` | userspace 不接管系统 TCP，22 端口进不来 | 必须用 Tailscale SSH，或换方案 B |
| `banner exchange: timed out` | 云端关了 `--ssh` | `tailscale set --ssh`（需 root） |
| `ssh: connect to host ... timed out` | 云端节点 offline | 云端 `tailscale up --authkey=...` |
| `tailscale status` 显示 `unexpected state: NoState` | 本机 tailscale 自己停了 | 本机 `tailscale down && tailscale up`（不需管理员） |
| `failed to connect to local tailscaled` | CLI 找 `/var/run/tailscale/tailscaled.sock`，但 daemon 用了自定义路径 | CLI 也加 `--socket=...` |
| `tailscale_1.104.5` 404 | 版本号不对 | 用 `1.104.7`（41386551 字节） |
| daemon 重启后节点 offline | 登录态丢失 | 每次 `up` 都带 `--authkey` |
| `TcpTestSucceeded = False` | ① daemon 没起 ② agent 没起 ③ 防火墙 | 容器内先自测 `127.0.0.1:2222` |
| tailscale 传输 0.05MB/s | 走 DERP 中继（无 TUN 设备） | **永不用于传大文件**，大文件走 ModelScope/HF |

---

## 四、备用方案：连 tailscale 都不通时

### 4.1 Cloudflare Tunnel（免费，无需公网 IP）

```bash
curl -L -o cf.tgz https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64.tgz
tar xzf cf.tgz
./cloudflared tunnel --url tcp://localhost:2222
# 会打印 xxx.trycloudflare.com 地址
```

本机连：`xxx.trycloudflare.com:PORT`

### 4.2 平台原生终端（兜底，一定能用）

所有 Notebook 平台都有网页终端：

| 平台 | 入口 |
|---|---|
| AI Studio | 左侧文件树上方「终端」图标，或 `文件 → 新建 → 终端` |
| JupyterLab | `File → New → Terminal` |
| ModelScope 创空间 | 右上角「终端」 |

**没有终端时用 `%%bash` 单元格**（本文所有容器侧命令都是这个格式）。

### 4.3 轮询式通道（最原始但 100% 可靠）

连终端都没有时，只能靠文件交换：

```python
# 容器内定时读命令文件、写结果文件（放到持久盘或网盘同步目录）
while True:
    if os.path.exists("/home/aistudio/work/cmd.txt"):
        cmd = open("/home/aistudio/work/cmd.txt").read().strip()
        os.remove("/home/aistudio/work/cmd.txt")
        r = subprocess.run(["bash","-lc",cmd], capture_output=True, text=True)
        open("/home/aistudio/work/result.txt","w").write(r.stdout + r.stderr)
    time.sleep(5)
```

---

## 五、连接建立后的第一件事

**永远先跑这三条**，确认机器身份和可用资源：

```bash
whoami; id -u; hostname                          # 身份与权限
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python3 -c "import torch;print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_capability())"
```

**`id -u` 是最关键的**：1000 = 非 root = 放弃 Tailscale SSH。

**`get_device_capability()` 第二关键**：`(7,0)` = V100 = 没有真 bf16（见教训 3）。
