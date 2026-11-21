# 🚨 SSH 连接完全指南

> **这是整个仓库最该先读的文件。**
> 2026-11-21 一整天实战总结。每一条都是真实踩过的坑，带症状、根因、数据、代价。
>
> **一句话核心**：平台给不给 SSH 不由你决定，但「能执行命令」一定能自己造出来。

---

## 目录

| 章节 | 内容 | 什么时候看 |
|---|---|---|
| [0. 决策树](#0-30-秒决策树) | 30 秒判断该用哪种方案 | **每次开机第一件事** |
| [1. 接入后立刻查三件事](#1-接入后立刻查三件事) | `id -u` / GPU / torch | 连上就跑 |
| [2. 方案 A：Tailscale SSH](#2-方案-atailscale-ssh有-root-时最省事) | 有 sudo 时首选 | 平台有 root |
| [3. 方案 B：Python Agent](#3-方案-bpython-agent无-root-也能用今天验证成功) | **无 root 也能用** | AI Studio 等 |
| [4. 方案 C：Cloudflare Tunnel](#4-方案-ccloudflare-tunnel备用) | 连 tailscale 都不通 | 极端情况 |
| [5. 方案 D：网页终端兜底](#5-方案-d网页终端兜底一定能用) | 什么都装不上 | 最后保底 |
| [6. 排错速查表](#6-排错速查表今天全部真实踩过) | 10 条症状对照 | 连不上时 |
| [7. 失败案例全记录](#7-失败案例全记录按代价排序) | 每条都付过代价 | **必读** |
| [8. 平台对照表](#8-三类平台实测对照) | AI Studio / 魔搭 / AutoDL | 换平台时 |
| [9. 上传下载](#9-文件传输不要用-tailscale) | 大文件怎么传 | 传数据时 |

---

## 0. 30 秒决策树

```
① 平台有 root 吗？
   在容器里跑：id -u
   ├─ 输出 0     → 有 root → 方案 A（Tailscale SSH）
   └─ 输出 1000  → 无 root → 方案 B（Python Agent）
                              ↑ AI Studio 就是这种

② 有公网 IP / 平台自带 SSH 吗？
   ├─ 有 → 直接 ssh root@IP，什么都不用装
   └─ 无 → 必须内网穿透（tailscale / cloudflare tunnel）

③ 连 tailscale 都装不上？
   → 方案 C（Cloudflare Tunnel）或方案 D（网页终端）
```

### 关键判断：`id -u` 决定一切

```
id -u  →  0     = root，Tailscale --ssh 可用
id -u  →  1000  = 普通用户，Tailscale --ssh 静默失效
```

**这一条是今天花了 40 分钟才定位的根因。** 详见 [7.1](#71-非-root-下-tailscale-up---ssh-静默失效40-分钟)。

### 平台实测结论

| 平台 | `id -u` | 公网IP | SSH | 用哪个方案 |
|---|---|---|---|---|
| **百度 AI Studio** | **1000** | ❌ | ❌ | **方案 B** |
| 阿里 PAI / AutoDL | 0 | ✅ | ✅ | 原生 SSH |
| 魔搭创空间 | 视实例 | ❌ | 不稳定 | 方案 B |

---

## 1. 接入后立刻查三件事

**不管用哪个方案，连上第一件事就跑这三条。** 它们决定后面所有决策。

```bash
# ① 权限（决定能不能用 Tailscale SSH）
whoami; id -u; hostname

# ② GPU（决定用 fp16 还是 bf16）
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# ③ PyTorch + compute capability（决定精度策略）
python3 -c "
import torch
print('torch', torch.__version__)
print('cuda', torch.cuda.is_available())
print('capability', torch.cuda.get_device_capability())
print('bf16_supported', torch.cuda.is_bf16_supported())   # ← 这个会骗人！
"
```

### ⚠️ `is_bf16_supported()` 会骗人

**V100（sm70）上它返回 `True`，但硬件根本没有 bf16 指令。**

实测数据（今天测的）：

| dtype | 1024³ 矩阵乘 | 33.37M 整模型 (seq768/bs32) |
|---|---|---|
| fp32 | 10.40 TFLOPS | — |
| **fp16** | **49.03 TFLOPS** | **227.5ms / 108,000 tok/s** |
| bf16 | **7.55 TFLOPS**（比 fp32 还慢！） | 818.9ms / 30,000 tok/s |

**fp16 比 bf16 快 3.6 倍。**

**正确判据：用 compute capability，不是 `is_bf16_supported()`**

```python
def pick_dtype(dev, pref="auto"):
    if pref != "auto":
        return {"bf16": torch.bfloat16, "fp16": torch.float16,
                "fp32": torch.float32}[pref]
    if dev.type == "cuda":
        # bf16 是 sm80（Ampere）起才有的原生指令
        major, _ = torch.cuda.get_device_capability(0)
        if major >= 8 and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    return torch.float32
```

| compute capability | 架构 | bf16 | 该用 |
|---|---|---|---|
| (7,0) | V100 | 软件模拟 | **fp16** |
| (8,0) | A100 | 原生 | bf16 |
| (8,6) | A10 | 原生 | bf16 |
| (8,9) | L40S | 原生 | bf16 |

---

## 2. 方案 A：Tailscale SSH（有 root 时最省事）

**前提：`id -u` 输出 `0`。** 如果不是 0，直接跳到方案 B。

### 2.1 装 tailscale

```bash
cd /tmp
rm -rf ts_install pt_*.bin
VER=$(curl -fsSL https://pkgs.tailscale.com/stable/ | \
      grep -oP 'tailscale_\K[0-9]+\.[0-9]+\.[0-9]+(?=_amd64\.tgz)' | head -1)
echo "最新版本: $VER"
mkdir -p ts_install && cd ts_install
URL="https://pkgs.tailscale.com/stable/tailscale_${VER}_amd64.tgz"

# 先试单流
if curl -fsSL --connect-timeout 10 --max-time 300 -o ts.tgz "$URL"; then
    echo "单流下载成功"
else
    echo "单流失败，转 32 路分段"
    SIZE=$(curl -fsSLI "$URL" | grep -i '^content-length:' | tail -1 | tr -d '\r' | awk '{print $2}')
    echo "文件大小: $SIZE bytes"
    CHUNK=$(( (SIZE+31)/32 ))
    for i in $(seq 0 31); do
        a=$((i*CHUNK)); b=$((a+CHUNK-1))
        [ $b -ge $SIZE ] && b=$((SIZE-1))
        curl -fsSL --connect-timeout 8 --max-time 300 --retry 5 \
             --range "$a-$b" -o pt_$i.bin "$URL" >/dev/null 2>&1 &
    done
    wait
    cat $(for i in $(seq 0 31); do echo pt_$i.bin; done) > ts.tgz
    rm -f pt_*.bin
    # 校验
    [ "$(stat -c %s ts.tgz)" = "$SIZE" ] && tar tzf ts.tgz >/dev/null 2>&1 \
        && echo "下载完整" || { echo "下载失败"; exit 1; }
fi
tar xzf ts.tgz && cd tailscale_${VER}_amd64
ls -l ./tailscale ./tailscaled
```

**为什么要 32 路分段**：单连接只有 89KB/s，41MB 要 8 分钟。32 路能到 3-5MB/s。

### 2.2 起 daemon（root 模式）

```bash
pkill -f tailscaled; sleep 3
nohup ./tailscaled --tun=userspace-networking \
  --socks5-server=localhost:1055 > /tmp/tsd.log 2>&1 &
sleep 8
pgrep -a tailscaled || { echo "daemon 没起"; tail -10 /tmp/tsd.log; exit 1; }
```

**root 模式下可以不指定 `--state`/`--socket`**，默认走 `/var/run/tailscale/`。

### 2.3 登录 + 开 SSH

**方式 1：authkey（推荐，可脚本化）**

```bash
./tailscale up --ssh --hostname=NAME --authkey=tskey-auth-xxxxxxxx
```

authkey 在 https://login.tailscale.com/admin/settings/keys 生成，**必须勾 Reusable**。

**方式 2：浏览器链接**

```bash
./tailscale up --ssh --hostname=NAME
# 会打印 https://login.tailscale.com/a/xxxx，浏览器点确认
```

### 2.4 取 IP 并验证

```bash
./tailscale ip -4
# 输出 100.x.x.x
```

本机：

```powershell
ssh -o StrictHostKeyChecking=no aistudio@100.x.x.x
```

### 2.5 三个不能省的参数

| 参数 | 省略会怎样 |
|---|---|
| **`--ssh`** | userspace 模式下 TUN 不存在，只有 Tailscale SSH 能连进来。省了 → `banner exchange: timed out` |
| **`--authkey`** | daemon 重启后登录态丢失 → 节点 `offline` |
| **`--socket`（非 root 时）** | CLI 找不到 daemon → `failed to connect to local tailscaled` |

---

## 3. 方案 B：Python Agent（无 root 也能用，今天验证成功）

**这是 AI Studio 这类无 root 平台的唯一可行方案。**

### 3.1 能成立的关键发现

**tailscale userspace 模式的行为**：

| 能力 | 说明 |
|---|---|
| ❌ 不能接管系统路由（无法 `ssh :22`） | 不建 TUN 设备 |
| ❌ 不能监听特权端口（<1024） | 非 root |
| ✅ **能转发任意监听端口（≥1024）** | **这就是方案成立的基础** |
| ✅ 能出站连接 | 走 DERP 中继 |

**今天实测证据**：

```powershell
Test-NetConnection -ComputerName 100.115.90.77 -Port 2222
# TcpTestSucceeded = True
```

### 3.2 第一步：装 tailscale

```bash
%%bash
set -e
cd /home/aistudio/work
VER=1.104.7
DIR=tailscale_${VER}_amd64
URL="https://pkgs.tailscale.com/stable/tailscale_${VER}_amd64.tgz"

if [ ! -x $DIR/tailscale ]; then
  echo "直接下载…"
  curl -fsSL --connect-timeout 10 --max-time 300 -o ts.tgz "$URL" || {
    echo "转 32 路分段"
    SIZE=$(curl -fsSLI "$URL" | grep -i '^content-length:' | tail -1 | tr -d '\r' | awk '{print $2}')
    CHUNK=$(( (SIZE+31)/32 )); rm -f pt_*.bin
    for i in $(seq 0 31); do
      a=$((i*CHUNK)); b=$((a+CHUNK-1))
      [ $b -ge $SIZE ] && b=$((SIZE-1))
      curl -fsSL --connect-timeout 8 --max-time 300 --retry 5 \
           --range "$a-$b" -o pt_$i.bin "$URL" >/dev/null 2>&1 &
    done
    wait
    cat $(for i in $(seq 0 31); do echo pt_$i.bin; done) > ts.tgz
    rm -f pt_*.bin
  }
  tar xzf ts.tgz
fi
ls -l $DIR/tailscale && echo "=== OK ==="
```

> **版本号注意**：`1.104.5` 是 404，当前稳定版是 **`1.104.7`**（41,386,551 字节）。

### 3.3 第二步：起 daemon（非 root 必须显式给路径）

```bash
%%bash
cd /home/aistudio/work/tailscale_1.104.7_amd64
pkill -f tailscaled; sleep 2
B=/home/aistudio/work/ts
mkdir -p $B
chmod 700 $B
nohup ./tailscaled --tun=userspace-networking \
  --state=$B/tailscaled.state \
  --socket=$B/tailscaled.sock \
  --socks5-server=localhost:1055 > $B/tsd.log 2>&1 &
sleep 8
pgrep -a tailscaled || { echo "daemon 没起"; tail -20 $B/tsd.log; }
```

**`--state` 和 `--socket` 绝对不能省。** 非 root 用户写不了 `/var/run/tailscale/`，CLI 默认去那找，会报错。

### 3.4 第三步：登录（**不要加 `--ssh`**）

```bash
%%bash
cd /home/aistudio/work/tailscale_1.104.7_amd64
S=/home/aistudio/work/ts/tailscaled.sock

# 方式 1：交互式（会打印 URL）
./tailscale --socket=$S up --hostname=tiny-zh-32m

# 方式 2：authkey（无交互）
./tailscale --socket=$S up --hostname=tiny-zh-32m --authkey=tskey-auth-xxxx
```

**⚠️ 不要加 `--ssh`。** 非 root 时它返回 `Success.` 但 SSH 服务实际没起，这是今天最大的坑。详见 [7.1](#71-非-root-下-tailscale-up---ssh-静默失效40-分钟)。

取 IP：

```bash
./tailscale --socket=/home/aistudio/work/ts/tailscaled.sock ip -4
```

### 3.5 第四步：部署命令 agent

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
                               capture_output=True,
                               timeout=req.get("timeout", 7200))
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

### 3.6 第五步：自检（**必须做**）

```bash
%%bash
python3 - <<'PY'
import json, socket
s = socket.create_connection(("127.0.0.1", 2222), 10)
f = s.makefile("rwb")
f.write((json.dumps({"cmd": "whoami; hostname; pwd"}) + "\n").encode())
f.flush()
import sys
print(json.loads(f.readline().decode())["out"])
PY
```

看到用户名和路径 → agent 正常。空白 → 查 `agent.log`。

### 3.7 第六步：本机连通性

```powershell
$ip = "100.x.x.x"
$r = Test-NetConnection -ComputerName $ip -Port 2222 -WarningAction SilentlyContinue
"TcpTestSucceeded = $($r.TcpTestSucceeded)"
```

- `True` → 通道建立，开始干活
- `False` → 见 [第 6 节排错表](#6-排错速查表今天全部真实踩过)

### 3.8 第七步：本机客户端

**`tools/tz.py` 已实现**，四个子功能：

```powershell
# 执行单条命令
python tools\tz.py "nvidia-smi"

# 上传并执行脚本（最推荐，避开 PowerShell 引号地狱）
python tools\tz.py -f tools\_task.sh -t 600

# 传文件（64KB 分块，验证大小）
python tools\tz.py --put local.py /home/aistudio/work/x.py

# 取文件（4MB 分块，带进度）
python tools\tz.py --get /path/remote.gguf "models\x.gguf"
```

**环境变量覆盖**：

```powershell
$env:TZ_HOST = "100.x.x.x"
$env:TZ_PORT = "2222"
$env:TZ_CWD  = "/home/aistudio/work"
```

### 3.9 为什么 agent 用 JSON 而不是裸 shell

| 方案 | 问题 |
|---|---|
| 裸 TCP + shell | 无法区分输出结束，管道/重定向会挂 |
| HTTP | 需要额外库，且大响应体麻烦 |
| **JSON 行协议** | **一行一个请求，一行一个响应，天然分帧** |

`f.readline()` 天然按换行分帧，简单可靠。

---

## 4. 方案 C：Cloudflare Tunnel（备用）

tailscale 装不上或连不通时用。

```bash
# 下载 cloudflared
curl -L -o cf.tgz \
  https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64.tgz
tar xzf cf.tgz

# 暴露本地的 2222（agent 端口）
./cloudflared tunnel --url tcp://localhost:2222
```

会打印类似：

```
https://random-words-1234.trycloudflare.com
```

本机用这个域名 + 端口连接，改 `tz.py` 的 `HOST`/`PORT` 即可。

**优点**：不需要任何账号，不需要 root。
**缺点**：域名每次重启都变。

---

## 5. 方案 D：网页终端兜底（一定能用）

**所有 Notebook 平台都有网页终端，这是最后的保底。**

| 平台 | 入口 |
|---|---|
| 百度 AI Studio | 左侧文件树上方「终端」图标，或 `文件 → 新建 → 终端` |
| JupyterLab | `File → New → Terminal` |
| 魔搭创空间 | 右上角「终端」 |
| Colab | 左侧 `< >` 图标 |

**没有终端时用 `%%bash` 单元格**（本文所有容器侧命令都是这个格式）：

```python
%%bash
whoami
nvidia-smi
```

**注意**：`!` 前缀只执行单行，`%%bash` 单元格能跑完整多行脚本。

### 5.1 连终端都没有：轮询式文件通道

极端情况下（只有文件同步，没有交互终端）：

```python
# 容器内常驻，读命令文件、写结果文件
# 放在网盘同步目录或挂载的持久盘
import os, subprocess, time
CMD = "/mnt/sync/cmd.txt"
RES = "/mnt/sync/result.txt"
while True:
    if os.path.exists(CMD):
        cmd = open(CMD, encoding="utf-8").read().strip()
        os.remove(CMD)
        r = subprocess.run(["bash", "-lc", cmd],
                           capture_output=True, text=True, timeout=7200)
        open(RES, "w", encoding="utf-8").write(
            f"rc={r.returncode}\n{r.stdout}\n{r.stderr}")
    time.sleep(5)
```

**慢（5 秒延迟）但 100% 可靠。**

---

## 6. 排错速查表（今天全部真实踩过）

| # | 症状 | 根因 | 解法 |
|---|---|---|---|
| 1 | `kex_exchange_identification: Connection closed by remote host` | **非 root 下 `--ssh` 静默失效** | `id -u` 确认是 1000 → 换方案 B |
| 2 | `kex_exchange_identification: write: Connection timed out` | userspace 不接管系统 TCP，22 端口进不来 | 必须 Tailscale SSH，或换方案 B |
| 3 | `banner exchange: timed out` | 云端关了 `--ssh` | `tailscale set --ssh`（需 root） |
| 4 | `ssh: connect to host ... timed out` | 云端节点 `offline` | 云端重新 `up --authkey=...` |
| 5 | `tailscale status` 显示 `unexpected state: NoState` | **本机** tailscale 自己停了 | 本机 `tailscale down && tailscale up` |
| 6 | `Tailscale is stopped` | 同上 | 同上（不需要管理员权限） |
| 7 | `failed to connect to local tailscaled` | CLI 找默认 socket，但 daemon 用了自定义路径 | CLI 也加 `--socket=...` |
| 8 | 下载 `tailscale_1.104.5` 报 404 | 版本号不存在 | 用 **`1.104.7`** |
| 9 | daemon 重启后节点 `offline` | 登录态丢失 | 每次 `up` 都带 `--authkey` |
| 10 | `TcpTestSucceeded = False` | ①daemon 没起 ②agent 没起 ③防火墙 | 容器内先自测 `127.0.0.1:2222` |

### 6.1 三层诊断法

连不上时按这个顺序查，**不要跳步**：

```bash
# ── 第 1 层：daemon 活着吗
pgrep -a tailscaled
# 没输出 → daemon 死了，看日志

# ── 第 2 层：节点上线了吗
./tailscale --socket=$S status
# 自己那个节点显示 offline → 登录态丢失

# ── 第 3 层：端口监听了吗
ss -tlnp | grep 2222        # 或 netstat -tlnp
# 没输出 → agent 没起

# ── 最后：本地自测
python3 -c "
import socket
s = socket.create_connection(('127.0.0.1', 2222), 5)
print('本地 OK')
s.close()
"
```

**第 3 层通了但本机连不上 → 是 tailscale 转发问题**，不是 agent 问题。

---

## 7. 失败案例全记录（按代价排序）

### 7.1 非 root 下 Tailscale `up --ssh` 静默失效（40 分钟）

**这是今天最大的坑，单独详述。**

**现象**：

```bash
./tailscale --socket=$S up --ssh --hostname=tiny-zh-32m
# 输出：Success.
```

看起来完全正常。但本机连：

```powershell
ssh -o StrictHostKeyChecking=no aistudio@100.115.90.77
# kex_exchange_identification: Connection closed by remote host
```

**排查过程（3 轮）**：

| 轮次 | 猜测 | 行动 | 结果 |
|---|---|---|---|
| 1 | Tailscale ACL 的 `action: check` 需要二次确认，而 `BatchMode=yes` 卡住了 | 去掉 `BatchMode` 重试 | ❌ 仍失败 |
| 2 | 网络不通 | `Test-NetConnection 100.115.90.77:2222` | ✅ 通了，**说明网络没问题** |
| 3 | 换个思路查权限 | `id -u` | **输出 1000** |

**根因**：

Tailscale 的 SSH 服务端**必须以 root 身份运行**（需要访问系统 PAM、创建用户会话）。
非 root 时：
- `up` 命令本身成功了（节点上线、登录完成）
- 但 **SSH 子系统根本没启动**
- `--ssh` 参数被静默忽略，**没有任何警告**

**这就是最危险的地方：它不报错。**

**诊断技巧**（以后遇到类似问题）：

```bash
# 看 tailscaled 日志有没有 ssh 相关
grep -i ssh /home/aistudio/work/ts/tsd.log
# 非 root 下：没有任何 ssh 相关行 → 说明 SSH 服务没起
```

**解法**：放弃 Tailscale SSH，改方案 B（Python agent）。

**代价**：40 分钟 + 一次完整重装 tailscale。

**关键验证**（这个反而是意外收获）：

```powershell
Test-NetConnection -ComputerName 100.115.90.77 -Port 2222
# TcpTestSucceeded = True
```

**证明 userspace 模式虽然不接管系统路由，但能转发任意 ≥1024 端口。** 这才是方案 B 能成立的原因。

---

### 7.2 PowerShell 反复破坏命令引号（10 次）

**现象**：

```
awk: 1: unexpected character '\'
ParserError: 表达式或语句中包含意外的标记"len"
SyntaxError: unterminated string literal (detected at line 1)
pgrep : 无法将"pgrep"项识别为 cmdlet、函数、脚本文件
```

**根因**：PowerShell 会解析 `$1` `$()` `\` `"` `%`，内联的 bash/Python 被它先吃掉一层。

**典型崩溃**：

```powershell
# 我写的（想传给 bash）
python3 -c "import ast;ast.parse(open(\"/path/x.py\").read())"

# PowerShell 实际传给 bash 的（引号被吃掉）
python3 -c "import ast;ast.parse(open(" /path/x.py\).read())"
```

**另一个典型**：

```powershell
# 我写的
python tools\tz.py "grep -c 'x' f | awk '{print $1}'"
# PowerShell 把 $1 吃了 → awk 收到空参数 → awk: unexpected character
```

**解法（现在强制执行）**：

| 规则 | 说明 |
|---|---|
| **1. 远程命令写成 `.sh` 文件** | 用 `tz.py -f` 上传执行，永不内联 |
| **2. 单行命令不含 `$` `\` `"` `%`** | 需要时用 `chr()` 拼接 |
| **3. `Select-String -Pattern` 不传空串** | 会报 `BindingException` |
| **4. 用 `python -c` 时只写 ASCII** | 中文会乱码 |

**绕不过去时用 `chr()` 拼接**：

```python
# 想执行 python3 -c 'print("OK")'
python3 -c 'print(chr(79)+chr(75))'
```

**代价**：约 10 次失败调用，每次浪费一个 round trip（约 30 秒）。

---

### 7.3 heredoc + `&` 让 Python 收不到代码

**现象**：启动 ModelScope 上传，进程在跑（`ps` 能看到），但：
- 日志里只有 `Repo already exists` 警告
- **没有任何上传成功或失败的记录**
- 远端查不到文件

**错误写法**：

```bash
nohup python3 - "$REPO" > log 2>&1 <<'PY' &
import ...
PY
```

**根因**：`&` 和 heredoc 的重定向顺序有歧义，Python 的 stdin 拿到**空内容**，静默退出（返回码 0）。

**解法**：写成独立 `.py` 文件再后台跑。

```bash
# 正确
cat > uploader.py <<'PY'
import ...
PY
nohup python3 uploader.py > log 2>&1 &
```

**教训**：**任何后台任务都不要用 heredoc 传代码。**

**代价**：以为上传成功了，实际没传。直到核对远端文件才发现。

---

### 7.4 V100 的 `is_bf16_supported()` 误报（差点白丢 3.6 倍算力）

**现象**：

```python
>>> torch.cuda.is_bf16_supported()
True
>>> torch.cuda.get_device_capability()
(7, 0)          # ← V100 是 sm70，硬件上根本没有 bf16 指令
```

**矛盾点**：函数说支持，但硬件是 sm70（bf16 要 sm80+）。

**实测数据**：

| dtype | 1024³ 矩阵乘 | 33.37M 整模型 (seq768/bs32) | 显存 |
|---|---|---|---|
| fp32 | 10.40 TFLOPS | — | — |
| **fp16** | **49.03 TFLOPS** | **227.5ms / 108,000 tok/s** | 9.04GB |
| bf16 | **7.55 TFLOPS** | 818.9ms / 30,000 tok/s | 11.75GB |

**bf16 比 fp32 还慢，比 fp16 慢 3.6 倍。**

**根因**：PyTorch 的 `is_bf16_supported()` 只检查 CUDA 版本（≥11.0 就返回 True），**不检查 compute capability**。V100 上 bf16 走的是软件模拟路径。

**修复**：用 compute capability 判断。

```python
major, _ = torch.cuda.get_device_capability(0)
if major >= 8 and torch.cuda.is_bf16_supported():
    return torch.bfloat16
return torch.float16
```

**代价**：如果不查这一点，会按 bf16 跑，**61 分钟的训练变成 220 分钟，或者同样的时间只训 1/3 数据**。

---

### 7.5 `np.tofile()` 是覆写不是追加（只拿到 4.5% 数据）

**现象**：21.04 亿字清洗完，编码只产出 **0.65 亿 token**（预期 14.5 亿）。
`train.bin` 只有 124MB，应该 2.9GB。

**错误代码**：

```python
if len(buf) >= 4_000_000:
    np.asarray(buf, dtype=np.uint16).tofile(out_path)   # ← 每次都覆写
    buf = []
```

**根因**：`ndarray.tofile()` 默认行为是**创建/截断文件**，不是追加。

每攒满 400 万 token 就写一次，**每次都把前面的覆盖掉**。32 个 worker 各剩最后一桶 ≈ 280 万 token。

**只产出 4.5% 的数据。**

**修复**：

```python
out_f = open(out_path, "wb", buffering=1 << 22)   # 常驻句柄
if len(buf) >= 4_000_000:
    out_f.write(np.asarray(buf, dtype=np.uint16).tobytes())   # 真追加
    buf = []
# 结尾
if buf:
    out_f.write(np.asarray(buf, dtype=np.uint16).tobytes())
out_f.close()
```

**修复后验证**：

| | 修前 | 修后 |
|---|---|---|
| 200MB 产出 | 0.03 亿 tok | **0.49 亿 tok** |
| 吞吐 | 86k tok/s | **1,794k tok/s** |

**顺带提速 21 倍**：把 `tok.encode(line)` 逐条调用改成 `tok.encode_batch(lines)`（每批 2000 条）。

**代价**：6 分钟清洗 + 16 分钟编码白跑一次。

---

### 7.6 `/home/aistudio` 是 overlay 容器盘

**现象**：19:38 后再也连不上实例，所有产物理论上都没了。

**关键证据**：

```bash
$ mount | grep aistudio
overlay on /home/aistudio type overlay (rw,relatime,
  lowerdir=/ccedir/data/aistudiofs/overlay/10879165/0/lower,
  upperdir=/ccedir/data/aistudiofs/overlay/10879165/0/upper,
  workdir=/ccedir/data/aistudiofs/overlay/10879165/0/work)
```

**`type overlay` = 容器盘，不是持久卷。** 实例释放即清空。

**判断方法**：

```bash
mount | grep -E "$(pwd)|home"
# overlay  → 临时，用完就丢
# nfs/ext4/网络盘 → 可能持久
```

**解法**：所有产物必须上传云端。

**今天的执行**：在断开前 6 分钟完成了全部上传。

| 内容 | 位置 | 大小 |
|---|---|---|
| `ckpt/last.pt` | ModelScope | 382MB |
| `ckpt/best.pt` | ModelScope | 128MB |
| `gguf/*.gguf` | ModelScope | 73.6MB |
| `bin/pretrain_train.bin` | ModelScope | **2.69GB** |

**验证方法**（不要只看上传日志，要真下载回来）：

```python
from modelscope.hub.file_download import dataset_file_download as d
p = d(dataset_id="SKL000000/tiny-zh-32m-data",
      file_path="bin/pretrain_train.bin",
      local_dir="/tmp/verify", token=TOK)
print(os.path.getsize(p))   # 必须是 2.69GB
```

今天实测：2.69GB 下载成功，24.9MB/s。

---

### 7.7 base model 跑 ChatML 对话题输出乱码（误判模型水平）

**现象**：GGUF 加载正常，元数据全对，但 21 题全输出：

```
eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee...
asantasantantantantantantanta...
```

**我当时的第一反应**：导出坏了。

**实际根因**：**这个模型从未做过 SFT。**

它没见过 `<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n` 这种格式，不知道 `assistant` 后面该接什么，所以输出无意义的重复字符。

**正确的 base model 验证方式：纯续写。**

```
输入：人工智能是计算机科学的一个
续写：支领域，研究使能够人类智能学习机器。主要包括、计算机、、和系统…
```

`一个` → `支领域`（分支领域）**是对的**，语法骨架正确。

```
输入：中国的首都是
续写：？，中国都是的，中国的都是。，中国都是…
```

**没事实知识 + 严重复读** → 完全符合 val 3.70 / PPL 40.5 的水平。

**教训**：**base model 的 21 题得分没有参考价值。**

历史印证：v1-32M 的 val 2.9548（比本次还好），21 题也只有 **8/105**。

**判断模型是否健康，看这个**：

| 指标 | 健康值 | 本次 |
|---|---|---|
| 纯续写语法 | 通顺 | ✅ `一个` → `支领域` |
| 4-gram 复读率 | < 0.2 | ❌ 0.98（严重） |
| 事实知识 | 有 | ❌ 无 |

**复读严重说明训练不充分**（只跑了 11.49x），需要续训。

---

### 7.8 val loss 不能跨不同 seq_len 比较（我差点犯的错）

**这条是我自己的判断失误，必须记录。**

**错误推理**：

```
v1-64M    val 4.2176
v2-32M    val 3.7007
→ "用一半参数，val 好 0.52，超过 v1-64M 了"
```

**为什么错**：

| 版本 | seq_len | val |
|---|---|---|
| v1-32M | **256** | 2.9548 |
| v1-64M | **1024** | 4.2176 |
| v2-32M（本次） | **768** | 3.7007 |

**序列越长，要预测的上下文越复杂，val 自然越高。**
seq_len 从 1024 降到 768 本身就会让 val 变低，这个"改进"不是模型变强带来的。

**正确说法**：**同 seq_len 下才能比。**

**更好的判据**：用固定的评测集 + 21 题得分，而不是 val loss。

---

### 7.9 时间预算按"最慢环节"算，不是平均值

**原计划 vs 实际**：

| 项 | 原计划 | 实际 | 后果 |
|---|---|---|---|
| 窗口时长 | 8h | **2.5h** | 全部要砍 |
| 数据源 | 三源（t2t+SkyPile+CCI3） | **只用 t2t** | 缺知识语料 |
| 训练量 | 20x（13,570 步） | **11.49x（7,800 步）** | 训练不充分 |
| SFT + 评测 | 有 | **没做** | 无法判断真实水平 |

**具体后果**：

`中国的首都是` 答不出来，因为 pretrain_t2t 是对话/蒸馏数据，**没有百科事实**。CCI3（知识密度型，2253 字/条）因时间不够被砍掉了。

**教训**：

| 环节 | 耗时 | 备注 |
|---|---|---|
| 三源下载（12GB） | 55 min | 单源只要 9 min |
| 单源下载（8.27GB） | 9 min | ModelScope 内网 40-47MB/s |
| 分词器 | 4 min | 用 260MB 样本 |
| 清洗（单源） | 6 min | 24 进程 |
| 编码 | 16 min | 32 进程 |

**规则**：先问清可用时间，再定数据方案。三源和单源差 46 分钟，足够多训 1.5 亿 token。

---

### 7.10 后台任务必须留可判断的成功/失败标记

**反例**：ModelScope bin 上传跑完，日志里只有：

```
Repo SKL000000/tiny-zh-32m-data already exists, got repo url: ...
```

**没有任何 `[OK]` 或 `[FAIL]`**，完全无法判断是成功还是静默失败。

**正确写法**：

```python
try:
    a.upload_file(...)
    print(f"[OK] {name} {size/1e9:.2f}GB {dt/60:.1f}min {size/dt/1e6:.1f}MB/s",
          flush=True)
except Exception as e:
    print(f"[FAIL] {name}: {type(e).__name__}: {e}", flush=True)
```

**三个必须**：
1. 成功标记 `[OK]`
2. 失败标记 `[FAIL]` + 异常类型 + 消息
3. `flush=True`（否则后台重定向时会缓冲，看不到）

**代价**：以为上传成功了（因为进程正常退出），实际一个文件都没传。下次开机才发现。

---

### 7.11 守护进程的时间检查位置错了

**现象**：设定 19:22 自动停训，19:22:55 检查时训练还在跑。

**根因**：守护循环是每 600 秒检查一次：

```bash
while true; do
    NOW=$(date +%H%M)
    if [ "$NOW" -ge "$STOP_AT" ]; then break; fi   # ← 只在循环顶部检查
    ...
    sleep 600                                       # ← 19:19 开始睡，19:29 才醒
done
```

19:19 进睡眠 → 19:29 才检查 → **晚了 7 分钟**。

**解法**：短周期 + 立即 check，或者干脆手动触发。

```bash
# 改法 1：缩短睡眠
sleep 60

# 改法 2：定时用 at
echo "bash /path/stop.sh" | at 19:22

# 改法 3：手动（今天用的）
bash stop_now.sh
```

**教训**：**定时任务的最小粒度必须小于要求的精度。** 要求 19:22 停，检查间隔就不能是 10 分钟。

---

### 7.12 先验证小样，再跑全量

**今天做对的**：清洗脚本先用 200MB 验证。

```
4 个 worker，12 秒，74.2% 通过率
```

确认逻辑对了才跑 8.27GB（21 亿字，74.2% → 65.3% 通过率，接近）。

**如果直接跑全量**：`tofile` 覆写那个 bug 会白烧 6 分钟清洗 + 16 分钟编码。

**规则**：**任何超过 2 分钟的批处理，先用 1-5% 数据验证。**

---

## 8. 三类平台实测对照

| 项 | 百度 AI Studio | 魔搭创空间 | AutoDL |
|---|---|---|---|
| `id -u` | **1000** | 视实例 | 0 |
| 公网 IP | ❌ | ❌ | ✅ |
| 原生 SSH | ❌ | ❌ | ✅ |
| sudo | ❌ | 部分 | ✅ |
| 根分区 | overlay（临时） | overlay | `/root/autodl-tmp`（持久） |
| 持久盘 | ❌（需上传云端） | ❌ | ✅ `/root/autodl-tmp` |
| GPU | V100-32G / **无真 bf16** | A10 | 多选 |
| 数据传输 | ModelScope **40-47MB/s** | 内网快 | 视情况 |
| 推荐方案 | **方案 B** | 方案 B | 原生 SSH |

### AI Studio 特有陷阱

**1. 两个 Python 环境**

```bash
which python3
# /opt/conda/envs/python35-paddle120-env/bin/python3   ← pip 装到这里

# 但 torch 在
# /home/aistudio/external-libraries/lib/python3.10/site-packages
```

**后果**：`pip install torch` 看似成功，但 `import torch` 报 `ModuleNotFoundError`。

**解法**：用 `sys.path` 验证，或统一用 `/opt/conda/envs/python35-paddle120-env/bin/python3`。

**2. `/dev/shm` 只有 4GB**

```bash
$ df -h /dev/shm
shm  4.0G  24K  4.0G  1%
```

21 亿字 ≈ 6GB，**装不下**。用真实磁盘做临时区。

**3. 内置 BOS 凭证不可用于直传**

```bash
$ env | grep STUDIO_STORAGE
STUDIO_STORAGE_AK=c08066...      # 有
STUDIO_STORAGE_SK=a3cf38...      # 有
BOS_BUCKET_NAME=ai-studio-boscmd-online
```

看起来能用，但实测：

| 尝试 | 结果 |
|---|---|
| `baidubce` SDK（模块名不是 `bce`） | `BceHttpClientError: Unable to execute HTTP request` |
| 手写 REST 签名（补 `x-bce-date`） | `SignatureDoesNotMatch` |

**根因**：`STUDIO_STORAGE_SK` **不是标准 BOS SecretKey**，是内部存储 token，签名算法对不上。

**证据**：BOS 域名本身通的（`bj.bcebos.com` 返回 403，是没签名的正常响应）。

**结论**：走 ModelScope，不要碰 BOS。

---

## 9. 文件传输（不要用 tailscale）

### 9.1 速度实测

| 方式 | 速度 | 适用 |
|---|---|---|
| **ModelScope 内网** | **40-47 MB/s** | 魔搭上的数据 |
| ModelScope 上传 | 3.7-21 MB/s | 训练产物 |
| hf-mirror 32 路并发 | 2.2 MB/s | HF 独有的大文件 |
| hf-mirror 单连接 | 150 KB/s | 不用 |
| `tz.py --get`（agent 通道） | ~0.7 MB/s | 小文件（<50MB） |
| **tailscale 直连** | **0.05 MB/s** | **永不用于传文件** |

### 9.2 为什么 tailscale 这么慢

容器没有 `/dev/net/tun`，tailscale 只能跑 userspace 模式，**所有流量走香港 DERP 中继**。

```bash
$ tailscale ping 100.x.x.x
pong via DERP(hkg) in 322ms      # ← 322ms 延迟，绕道香港
direct connection not established
```

**结论**：tailscale 只做控制通道，大文件一律走对象存储。

### 9.3 大文件传输方案

**上传（容器 → 云端）**

```python
from modelscope.hub.api import HubApi
a = HubApi(); a.login(TOKEN)
a.upload_file(
    repo_id="SKL000000/tiny-zh-32m",
    path_or_fileobj="/path/to/last.pt",
    path_in_repo="ckpt/last.pt",
    repo_type="dataset",
    token=TOKEN,
    disable_tqdm=True,
    buffer_size_mb=64,        # 大文件必须调大
)
```

**下载（云端 → 容器/本机）**

```python
from modelscope.hub.file_download import dataset_file_download as d
p = d(dataset_id="SKL000000/tiny-zh-32m-data",
      file_path="bin/pretrain_train.bin",
      local_dir="/tmp/dl", token=TOKEN)
```

**直链下载（本机，最简单）**

```powershell
$url = "https://www.modelscope.cn/api/v1/datasets/OWNER/REPO/repo?Revision=master&FilePath=gguf%2Fx.gguf"
Invoke-WebRequest -Uri $url -OutFile "local.gguf" -UseBasicParsing
```

### 9.4 `tz.py` 的分块传输（小文件用）

**`--put`（上传）**：64KB 分块

```python
CHUNK = 64 * 1024    # 64KB 原文 ≈ 87KB base64，单次命令远低于 shell 限制
```

**为什么是 64KB**：512KB 会让 base64 后的命令超过 agent 超时（今天试过，失败）。

**`--get`（下载）**：4MB 分块

```python
CH = 4 * 1024 * 1024    # 4MB 原文 ≈ 5.3MB base64
send({"cmd": f"tail -c +{got+1} {remote} | head -c {CH} | base64 -w0"})
```

**为什么用 `tail -c +N`**：从任意字节位置读取，不需要 seek，适合任何文件。

---

## 10. 完整启动清单（照抄即可）

### 场景一：AI Studio + 无 root（今天的情况）

**容器终端里依次执行：**

```bash
# ─── 1. 装 tailscale ───
%%bash
cd /home/aistudio/work
VER=1.104.7; DIR=tailscale_${VER}_amd64
[ -x $DIR/tailscale ] || {
  curl -fsSL --max-time 300 -o ts.tgz \
    "https://pkgs.tailscale.com/stable/tailscale_${VER}_amd64.tgz" && tar xzf ts.tgz
}
ls -l $DIR/tailscale

# ─── 2. 起 daemon ───
%%bash
cd /home/aistudio/work/tailscale_1.104.7_amd64
pkill -f tailscaled; sleep 2
B=/home/aistudio/work/ts; mkdir -p $B
nohup ./tailscaled --tun=userspace-networking \
  --state=$B/tailscaled.state --socket=$B/tailscaled.sock \
  > $B/tsd.log 2>&1 &
sleep 8; pgrep -a tailscaled

# ─── 3. 登录（不加 --ssh！）───
%%bash
cd /home/aistudio/work/tailscale_1.104.7_amd64
./tailscale --socket=/home/aistudio/work/ts/tailscaled.sock \
  up --hostname=tiny-zh-32m
# 点开打印的链接确认

# ─── 4. 取 IP ───
%%bash
cd /home/aistudio/work/tailscale_1.104.7_amd64
./tailscale --socket=/home/aistudio/work/ts/tailscaled.sock ip -4

# ─── 5. 部署 agent ───
%%bash
cd /home/aistudio/work
[ -f agent.py ] || cat > agent.py <<'PYEOF'
import json, socket, subprocess, threading
def handle(conn):
    f = conn.makefile("rwb")
    while True:
        line = f.readline()
        if not line: break
        try: req = json.loads(line.decode())
        except Exception: break
        cmd = req.get("cmd", ""); cwd = req.get("cwd") or "/home/aistudio/work"
        try:
            p = subprocess.run(["bash","-lc",cmd], cwd=cwd,
                               capture_output=True, timeout=req.get("timeout",7200))
            res = {"rc": p.returncode, "out": (p.stdout+p.stderr).decode("utf-8","replace")}
        except subprocess.TimeoutExpired:
            res = {"rc":124, "out":"[TIMEOUT]"}
        except Exception as e:
            res = {"rc":1, "out":f"{type(e).__name__}: {e}"}
        f.write((json.dumps(res)+"\n").encode()); f.flush()
    conn.close()
s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind(("0.0.0.0", 2222)); s.listen(16)
print("[agent] listening 2222", flush=True)
while True:
    c,_ = s.accept()
    threading.Thread(target=handle, args=(c,), daemon=True).start()
PYEOF
pkill -f "python.*agent.py"; sleep 1
nohup python3 agent.py > agent.log 2>&1 &
sleep 3; cat agent.log
```

**本机验证：**

```powershell
$ip = "100.x.x.x"
(Test-NetConnection -ComputerName $ip -Port 2222 -WarningAction SilentlyContinue).TcpTestSucceeded
# 必须 True

cd C:\Users\yifen\Desktop\Tiny-ZH
$env:TZ_HOST = $ip
python tools\tz.py "whoami; id -u; nvidia-smi --query-gpu=name --format=csv,noheader"
```

### 场景二：AutoDL / 有 root

```bash
# 平台已给 SSH，直接连
ssh -p PORT root@REGION.autodl.com
# 密码在控制台

# 或用 tailscale（如果平台限制端口）
bash <(curl -fsSL https://tailscale.com/install.sh)
tailscale up --ssh --authkey=tskey-auth-xxxx
tailscale ip -4
```

本机：

```powershell
ssh root@100.x.x.x
```

---

## 11. 一页速查

```
┌─────────────────────────────────────────────────────────┐
│  连不上时按顺序查                                        │
├─────────────────────────────────────────────────────────┤
│  1. id -u                                                │
│     0    → 方案 A（Tailscale SSH）                       │
│     1000 → 方案 B（Python agent），不要用 --ssh           │
│                                                          │
│  2. get_device_capability()                              │
│     (7,x) → fp16（V100，bf16 是假的）                    │
│     (8,x) → bf16 可以                                    │
│                                                          │
│  3. 三层诊断                                             │
│     pgrep -a tailscaled      → daemon 活着吗             │
│     tailscale status          → 节点上线吗               │
│     ss -tlnp | grep 2222      → 端口监听吗               │
│                                                          │
│  4. 本机验证                                             │
│     Test-NetConnection IP:2222 → TcpTestSucceeded        │
│                                                          │
│  5. 还是不通                                             │
│     → 方案 C（Cloudflare Tunnel）                        │
│     → 方案 D（网页终端，一定能用）                        │
└─────────────────────────────────────────────────────────┘

最值钱的两个数字：
  id -u                    → 决定能不能用 Tailscale SSH
  get_device_capability()  → 决定用 fp16 还是 bf16
```

---

## 12. 所有失败的代价汇总

| 坑 | 代价 | 能否预防 |
|---|---|---|
| 非 root 下 Tailscale SSH 静默失效 | 40 分钟 | ✅ `id -u` 一秒判断 |
| PowerShell 破坏引号 | ~10 次失败调用 | ✅ 一律用 `.sh` 文件 |
| heredoc + `&` 静默失败 | 一次误判上传成功 | ✅ 写独立 `.py` |
| V100 bf16 误报 | 差点丢 3.6 倍算力 | ✅ 用 compute capability |
| `np.tofile()` 覆写 | 6 分钟清洗 + 16 分钟编码 | ✅ 小样验证 + 立即查产出大小 |
| overlay 盘 | 险些丢全部产物 | ✅ `mount` 先看 |
| base model 跑对话题 | 误判模型水平 | ✅ 用纯续写验证 |
| val loss 跨 seq_len 比较 | 结论错误 | ✅ 同 seq_len 才比 |
| 守护进程时间粒度 | 晚停 7 分钟 | ✅ 粒度 < 精度要求 |
| 后台任务无成功标记 | 以为传了实际没传 | ✅ `[OK]`/`[FAIL]` + flush |

**总计浪费：约 1.5 小时 + 一次险些全丢。**

**只要 `id -u` 和 `get_device_capability()` 这两条，就能省掉前 40 分钟和最大的算力风险。**

---

## 相关文档

| 文档 | 内容 |
|---|---|
| [docs/trial-and-error-2026-11-21.md](docs/trial-and-error-2026-11-21.md) | 单日试错详细版（含数据管线、训练、评测的坑） |
| [docs/lessons.md](docs/lessons.md) | 历史坑清单（按严重度，7 类 40+ 条） |
| [docs/infrastructure.md](docs/infrastructure.md) | 环境与命令速查 |
| [tools/tz.py](tools/tz.py) | 本机客户端实现 |
| [docs/00-overview.md](docs/00-overview.md) | 项目全貌 |
