# 试错全记录 — E3.1（Tiny-ZH-33.37M）

> 2026-11-21 单日实战 | 从零到 3.83 亿 token 预训练
> **记录原则：只写真实发生的、有具体症状和数据的。不写"应该注意"这种废话。**

---

## 一、环境与接入（耗时最长的一段）

### 1.1 AI Studio 不提供 SSH，且无 sudo

**现象**：想用 Tailscale SSH 连进去。装好 tailscale，`up --ssh` 返回 `Success.`，但本机连：

```
kex_exchange_identification: Connection closed by remote host
```

**排查过程**（3 轮，约 40 分钟）：
1. 以为是 ACL 的 `action: check` 需要二次确认 → 去掉 `BatchMode=yes` 重试 → 仍失败
2. 以为是网络 → `Test-NetConnection 100.115.90.77:2222` 通了，说明网络没问题
3. 最后查 `id -u` → **1000（非 root）**

**根因**：Tailscale 的 SSH 服务端**必须以 root 运行**。非 root 时 `up --ssh` 会回报成功（因为登录本身成功了），但 SSH 子系统根本没起。

**解法**：改用「反向命令通道」——容器内跑 Python socket agent 监听 2222，本机通过 tailscale 内网 IP 直连。

**关键验证**：
```powershell
Test-NetConnection -ComputerName 100.115.90.77 -Port 2222
# TcpTestSucceeded = True
```

**意外发现**：tailscale userspace 模式虽然不接管系统路由（不能 `ssh :22`），**但能转发任意监听端口**。这是整个方案成立的关键。

→ 完整手册见 [ssh-playbook.md](ssh-playbook.md)

---

### 1.2 PowerShell 反复破坏命令引号（约 10 次）

**现象**：

```
awk: 1: unexpected character '\'
ParserError: 表达式或语句中包含意外的标记"len"
SyntaxError: unterminated string literal
pgrep : 无法将"pgrep"项识别为 cmdlet
```

**根因**：PowerShell 会解析 `$1` `$()` `\` `"`，内联的 bash/Python 命令被它先吃掉一层。

**典型崩溃案例**：
```powershell
# 我写的
python3 -c "import ast;ast.parse(open(\"x.py\").read())"
# PowerShell 实际传给 bash 的
python3 -c "import ast;ast.parse(open(" x.py\).read())"
```

**解法（现在强制执行）**：
1. **所有远程命令写成 `.sh` 文件，用 `tz.py -f` 上传执行**
2. 单行命令里不出现 `$` `\` `"`，需要时用 `chr()` 拼接
3. `Select-String -Pattern` 里不要传空字符串

**代价**：约 10 次失败调用，每次浪费一个 round trip。

---

### 1.3 heredoc + `&` 组合让 Python 收不到代码

**现象**：启动了 ModelScope 上传，进程在跑，但日志里只有 `Repo already exists` 警告，**没有任何上传结果**，远端也查不到文件。

**错误写法**：
```bash
nohup python3 - "$REPO" > log 2>&1 <<'PY' &
import ...
PY
```

**根因**：`&` 和 heredoc 的重定向顺序有歧义，Python 的 stdin 拿到空内容，静默退出。

**解法**：写成独立 `.py` 文件，再 `nohup python3 file.py &`。

**教训**：**任何后台任务都不要用 heredoc 传代码。**

---

## 二、硬件与精度（省下 3.6 倍算力的关键）

### 2.1 V100 的 `is_bf16_supported()` 是误报

**现象**：`torch.cuda.is_bf16_supported()` 返回 **True**，但 V100 是 sm70，硬件上根本没有 bf16 指令。

**实测数据（这条最有价值）**：

| dtype | 1024³ 矩阵乘 | 33.37M 整模型 (seq768/bs32) |
|---|---|---|
| fp32 | 10.40 TFLOPS | - |
| **fp16** | **49.03 TFLOPS** | **227.5ms / 108,000 tok/s** |
| bf16 | **7.55 TFLOPS**（比 fp32 还慢） | 818.9ms / 30,000 tok/s |

**fp16 比 bf16 快 3.6 倍。**

**根因**：torch 的 `is_bf16_supported()` 只检查 CUDA 版本，不检查 compute capability。V100 上 bf16 走软件模拟。

**修复**（已写进 `train.py`）：

```python
def pick_dtype(dev, pref="auto"):
    if pref != "auto":
        return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[pref]
    if dev.type == "cuda":
        # 不要信 is_bf16_supported()：V100(sm70) 上它返回 True，但硬件不支持
        major, _ = torch.cuda.get_device_capability(0)
        if major >= 8 and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    return torch.float32
```

**判据**：bf16 是 **sm80（Ampere）** 起才有的原生指令。

**如果不查这一点，会按 bf16 跑，白丢 3.6 倍算力。**

---

### 2.2 `/dev/shm` 只有 4GB

**现象**：并行清洗分片写 `/dev/shm/tzparts`，报 `OSError: [Errno 28] No space left on device`。

**数据**：21 亿字 ≈ 6GB，`df -h /dev/shm` 显示 **4.0G**。

**解法**：改用真实磁盘目录 `/home/aistudio/work/tz/parts`，3TB 够用。

**教训**：写临时文件前先 `df -h` 目标目录。

---

## 三、数据管线（两个 bug，各损失 95% 数据）

### 3.1 `np.tofile()` 是覆写不是追加

**现象**：21.04 亿字清洗完，编码只产出 **0.65 亿 token**（预期 14.5 亿）。`train.bin` 只有 124MB，应该 2.9GB。

**错误代码**：
```python
if len(buf) >= 4_000_000:
    np.asarray(buf, dtype=np.uint16).tofile(out_path)   # ← 每次都覆写
    buf = []
```

**根因**：`ndarray.tofile()` 的默认行为是**创建/截断文件**，不是追加。每攒满 400 万 token 就写一次，**每次都把前面的覆盖掉**。最后只剩最后一桶 ≈ 280 万 token。

**只产出 4.5% 的数据。**

**修复**：
```python
out_f = open(out_path, "wb", buffering=1 << 22)
if len(buf) >= 4_000_000:
    out_f.write(np.asarray(buf, dtype=np.uint16).tobytes())   # 常驻句柄，真追加
    buf = []
```

**修复后验证**：

| | 修前 | 修后 |
|---|---|---|
| 200MB 产出 | 0.03 亿 tok | **0.49 亿 tok** |
| 吞吐 | 86k tok/s | **1,794k tok/s** |

**顺带提速 21 倍**：把逐条 `tok.encode()` 改成 `tok.encode_batch()`（每批 2000 条）。

---

### 3.2 `build_dataset.py` 的 val 切分溢出

**现象**：小语料时 `train=-19,971`（负数），训练时报 `ValueError: cannot mmap an empty file`。

**错误代码**：
```python
n_val = max(int(total * val_ratio), 20000)   # 下限 20000
split = total - n_val                        # total 很小时变负
```

**修复**：
```python
n_val = min(max(int(total * val_ratio), 20000), max(int(total * 0.05), 1))
split = total - n_val
assert split > 0, f"语料太小：total={total} tokens"
if os.path.getsize(train_path) == 0:
    raise RuntimeError("training split 为空")
```

---

### 3.3 分词器吃 13GB 内存

**现象**：`train_tokenizer.py` 喂 8.27GB 全量语料，进程 RSS 涨到 13.3GB，CPU 211%，3 分钟没完成。

**根因**：BPE trainer 统计词频需要保留所有文本；`max_lines=300000` 的限制在 `iter_texts` 里，但 `train_from_iterator` 会先 consume 完整个 iterator。

**解法**：**从文件不同位置抽 4 段各 65MB，共 260MB**。

```python
# 不能只取开头，语料有排序，截头会偏
offs = [int(size * f) for f in (0.05, 0.30, 0.60, 0.85)]
```

**结果**：260MB 样本 → 6400 词表，**249 秒**，压缩率 1.43 字/token。

**教训**：6400 词表的 BPE 不需要海量数据，200-300MB 足够且快得多。

---

### 3.4 LCCC 格式（历史坑，v1-64M 时踩的）

**现象**：`AttributeError: 'list' object has no attribute 'get'`

**根因**：LCCC 每行是 **list** 不是 dict：`["火锅 我 在 重庆", "哈哈哈哈 ！"]`

**附带**：LCCC 是**逐字切分**的，字间空格占 **38.1%**，必须挤压。

```python
RE_CJK_SPACE = re.compile(rf"(?<=[{_CJK}])\s+(?=[{_CJK}])")
s = RE_CJK_SPACE.sub("", t)   # "火锅 我 在 重庆" -> "我在重庆"
```

**本次决策**：**完全不用 LCCC。** 46 字碎片是 v1-64M 只拿 19/105 的根因。

---

## 四、训练与存档

### 4.1 `train.py` 没有 SIGTERM handler

**现象**：计划 19:22 自动停训，`kill -TERM` 会让进程**立刻退出**，不写最后的 checkpoint。

**代码依据**（`train.py` 第 435、451 行）：
```python
if (step + 1) % tcfg.save_every == 0 or step == total_steps - 1:
    save_ckpt(...)          # 只在 save_every 边界存
...
final_ck = {...}            # 循环结束才存
```

**解法**：杀之前先等最近的 save 落盘。

```bash
for i in $(seq 1 40); do
    AGE=$(( $(date +%s) - $(stat -c %Y last.pt) ))
    [ "$AGE" -lt 25 ] && break      # 刚存完，可以安全杀
    sleep 6
done
kill -TERM $PID
```

**最坏只丢 1 个 save 周期（300 步 ≈ 2.4 分钟）。**

---

### 4.2 `os.fsync` 打在只读 fd 上

**现象**：Windows 上训练存 ckpt 报 `OSError: [Errno 9] Bad file descriptor`。

**错误代码**：
```python
torch.save(obj, tmp)
with open(tmp, "rb") as f:      # ← 只读句柄
    os.fsync(f.fileno())
```

**根因**：Linux 上 fsync 只读 fd 恰好能过，Windows 直接 EBADF。**等于断电防护在 Windows 上完全失效。**

**修复**：
```python
with open(tmp, "wb") as f:
    torch.save(obj, f)
    f.flush()
    os.fsync(f.fileno())        # 自己持有写句柄
os.replace(tmp, path)
```

---

### 4.3 实例回收会清空 `/home/aistudio`

**现象**：19:38 后再也连不上 `100.115.90.77:2222`，实例已回收。

**关键事实**：`/home/aistudio` 挂载的是 **overlay 容器盘**：

```
overlay on /home/aistudio type overlay (rw,relatime,
  lowerdir=/ccedir/data/aistudiofs/overlay/10879165/0/lower,
  upperdir=/ccedir/data/aistudiofs/overlay/10879165/0/upper)
```

**不是持久盘。** 实例释放即全部清空。

**解法**：所有产物必须上传到 ModelScope / HF。

**今天的成果**：在断开前 6 分钟完成了全部上传，包括 2.69GB 的 bin。

---

## 五、ModelScope 上传

### 5.1 `create_dataset` 参数名不是 `repo_id`

**现象**：`TypeError: HubApi.create_dataset() got an unexpected keyword argument 'repo_id'`

**实际签名**：
```python
create_dataset(self, dataset_name: str, namespace: str, ...)
```

**用法**：
```python
a.create_dataset(dataset_name="tiny-zh-32m-data", namespace="SKL000000")
```

---

### 5.2 `upload_file` 必须显式 `repo_type="dataset"`

```python
a.upload_file(
    repo_id="SKL000000/tiny-zh-32m-data",
    path_or_fileobj=local_path,
    path_in_repo="bin/pretrain_train.bin",
    repo_type="dataset",           # ← 漏了会传到 model 仓库
    token=TOK,
    disable_tqdm=True,
    buffer_size_mb=64,
)
```

**实测速度**：2.88GB @ **3.7MB/s**（1.8 分钟）；382MB ckpt @ 21MB/s。

---

### 5.3 列的 API 要用 `repo/tree` 且不接受 `Root` 参数

**现象**：`/repo/files?Root=bin` 返回 `HTTP 405` / `10020000400 参数错误`。

**可用**：`GET /api/v1/datasets/{repo}/repo/tree?Revision=master`（只列根目录）

**最可靠的做法**：**用 `dataset_file_download` 真下载回来验证**。

```python
from modelscope.hub.file_download import dataset_file_download as d
p = d(dataset_id="SKL000000/tiny-zh-32m-data",
      file_path="bin/pretrain_train.bin",
      local_dir="/tmp/verify", token=TOK)
```

今天实测：2.69GB 下载成功，24.9MB/s。

---

### 5.4 百度 BOS 直传不通

**尝试过的**：
1. `baidubce` SDK（模块名是 `baidubce` 不是 `bce`）→ `BceHttpClientError: Unable to execute HTTP request`
2. 手写 REST 签名 → `SignatureDoesNotMatch`

**根因**：容器里的 `STUDIO_STORAGE_SK` **不是标准 BOS SecretKey**，而是内部存储 token，签名算法对不上。

**证据**：BOS 域名本身是通的（`bj.bcebos.com` 返回 403，是没签名的正常响应）。

**结论**：走 ModelScope，不要碰 BOS。

---

## 六、评测

### 6.1 base model 跑 ChatML 对话题会输出乱码

**现象**：GGUF 加载正常，但 21 题全输出 `eeeeeeee...`

**根因**：**这个模型从未做过 SFT。** 它没见过 `<|im_start|>user...<|im_start|>assistant` 格式，不知道 assistant 后面该接什么。

**正确的 base model 验证方式：纯续写。**

```
输入：人工智能是计算机科学的一个
续写：支领域，研究使能够人类智能学习机器。主要包括、计算机、、和系统…
```
（`一个` → `支领域` 是对的，语法骨架正确）

```
输入：中国的首都是
续写：？，中国都是的，中国的都是。，中国都是…
```
（没事实知识 + 严重复读 → 符合 val 3.70 / PPL 40.5 的水平）

**教训**：**base model 的 21 题得分没有参考价值。** v1-32M 的 val 2.95 也只有 8/105。

---

### 6.2 val loss 不能跨不同 seq_len 比较

**这条是我今天差点犯的错。**

| 版本 | seq_len | val |
|---|---|---|
| v1-32M | **256** | 2.9548 |
| v1-64M | **1024** | 4.2176 |
| v2-32M（本次） | **768** | 3.7007 |

**序列越长，要预测的上下文越复杂，val 自然越高。** 我一度说"用一半参数 val 好 0.52"，这是**不严谨的**——seq_len 从 1024 降到 768 本身就会让 val 变低。

**正确说法**：同 seq_len 下才能比。

---

### 6.3 `llama-perplexity` 的 PPL 不能当判据（历史坑）

遇到 EOS 会重置上下文。我们每句以 EOS 结尾，导致 PPL 虚高几十倍（PyTorch 21.15 vs llama.cpp 2024.95，**差 96 倍**）。

用 `llama-tokenize --ids` 逐 id 比对代替。

---

## 七、词表

### 7.1 词表校验要 decode 后再数汉字

**错误做法**：直接数 token 字面里的汉字。

**为什么错**：ByteLevel 之后 `山` 的 token 字面是 `å±±`（UTF-8 字节的 latin-1 表示）。直接数会得到 **0**，误判为坏词表。

**正确做法**：
```python
n_cjk = 0
for i in range(tok.get_vocab_size()):
    s = tok.decode([i])
    if any("\u4e00" <= c <= "\u9fff" for c in s):
        n_cjk += 1
```

**本次实测**：

| | 新词表 | minimind-3 |
|---|---|---|
| 特殊 token 单 token | **4/4** | 只有 2/4（`<\|pad\|>` 被切 6 段） |
| 中文单字单 token | 95/95 | 95/95 |
| 汉字 token 占比 | **71.1%** | 49.6% |

**我们的词表在特殊 token 处理上比 minimind 官方词表更正确。**

---

## 八、流程教训

### 8.1 时间预算必须按"最慢环节"算，不是平均值

原计划 8h 窗口，实际只有 2.5h。后果：

| 原计划 | 实际 | 影响 |
|---|---|---|
| 三源清洗（t2t+SkyPile+CCI3） | **只用 t2t 单源** | 缺知识语料 → `中国的首都是` 答不出 |
| 20x（13,570 步） | **11.49x（7,800 步）** | 训练不充分 |
| SFT + 评测 | **没做** | 无法判断真实水平 |

**教训**：**先问清可用时间，再定数据方案。** 三源下载 + 清洗要 55 分钟，单源只要 15 分钟。

---

### 8.2 先验证小样，再跑全量

**做对的事**：清洗脚本先用 200MB 验证（12 秒出结果，74.2% 通过率），确认逻辑对了才跑 8.27GB。

**如果直接跑全量**：`tofile` 覆写那个 bug 会白烧 16 分钟编码 + 6 分钟清洗。

**规则**：任何超过 2 分钟的批处理，先用 1-5% 数据验证。

---

### 8.3 后台任务必须留日志和进程检查

**反例**：ModelScope bin 上传跑完，日志里只有 `Repo already exists` 警告，**没有任何 `[OK]` 或 `[FAIL]`**，无法判断成功还是失败。

**正确做法**：
```python
try:
    upload(...)
    print(f"[OK] {name} {size/1e9:.2f}GB {dt/60:.1f}min", flush=True)
except Exception as e:
    print(f"[FAIL] {name}: {type(e).__name__}: {e}", flush=True)
```

**必须同时有**：成功标记 + 失败标记 + `flush=True`。事后能一眼判断。

---

### 8.4 每 10 分钟检查一次，不要盲等

**今天做对的**：设了守护进程，每 10 分钟把 step/loss/token/val 写进 `guard.log`。

**价值**：能及时发现
- 19:22 守护循环还在 sleep（因为 600 秒间隔，19:19 才开始睡）
- 训练在 19:23 才真正停（我手动触发的）

**如果没这个日志，会误以为已停。**

---

## 九、一句话总结

| 类别 | 最大的坑 | 代价 |
|---|---|---|
| **接入** | 非 root 环境下 Tailscale SSH 静默失效 | 40 分钟 |
| **硬件** | V100 的 bf16 是软件模拟 | 差点白丢 3.6 倍算力 |
| **数据** | `np.tofile()` 覆写 | 只拿到 4.5% 数据 |
| **持久化** | `/home/aistudio` 是 overlay | 实例回收全部清空 |
| **评测** | base model 跑对话题 | 误判模型水平 |

**最值钱的一条**：`id -u` 和 `get_device_capability()` 是接入后必须立刻查的两个数字。
