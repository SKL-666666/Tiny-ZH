# NOW — 当前进度

> 最后更新：2026-11-28 19:00
> 只记录「此刻在做什么」，历史见各级 README

---

## 当前任务

**Tiny-ZH-v2-33.37M** — [目录](Tiny-ZH-v2-32M训练/)

| 项 | 状态 |
|---|---|
| 架构 | ✅ 33,367,552 参数 |
| 预训练 25x | ✅ **8.33 亿 token，best val 3.5419（PPL 34.5）** |
| 云端资产 | ✅ 12GB 全部上传 ModelScope |
| 21 题（SFT 前） | ✅ 已测：**约 8/105**（人工判分） |
| tokenizer 缺陷 | ✅ 已定位（`assistant` → `as|sist|ant`） |
| 纯中文解码方案 | ✅ 已验证（零英文，复读率 0.062） |
| **SFT** | ⬜ **明天做** |
| GGUF 导出 | ⬜ |
| 最终评测 | ⬜ |

---

## 明天的任务（按顺序）

### 1. 修两个 bug（10 分钟）

**a) `encode_sft_parallel.py` worker 不退出**

`pkill -f encode_sft_parallel` 只杀主进程，48 个 `_sft_worker.py` 子进程继续抢 CPU，
导致预训练吞吐从 103k 掉到 79k。

修复：主进程加 `finally` 块，用 `process.terminate()` 清理所有 worker。

**b) ChatML 模板换中文角色词**

```python
ROLE_MAP = {"user": "用户", "assistant": "助手", "system": "系统"}
# 用户/助手/系统 都是单 token
# 模板从 12 tokens 降到 9
```

### 2. 编码 SFT（8 分钟）

```bash
python3 encode_sft_parallel.py \
  --tokenizer tokenizer/tokenizer.json \
  --src raw/sft_zh.jsonl \
  --out-dir bin --workers 48 --val-ratio 0.005
```

数据：8.1GB，2,706,830 条纯中文单轮对话（已过滤英文）。

### 3. SFT 训练（30 分钟）

```bash
python3 train.py --mode sft \
  --init out/pretrain/best.pt \
  --data bin --out out/sft \
  --seq-len 512 --micro-batch 32 --grad-accum 2 \
  --lr 1e-4 --epochs 2 --dtype fp16
```

### 4. 人工判分 21 题

**不要信自动评分**（地板分 62/105）。必须人工复核。

**预期：25-40/105。**

---

## 关键决策记录

### 25x 是终点，不再往上堆

| 证据 | 数据 |
|---|---|
| val 饱和 | 15200→16972（8700万 token），val 只降 0.007 |
| 容量分析 | FFN 每层 2.56M 参数 vs minimind-3 的 5.60M，**容量只有 46%** |

**33M 的天花板在 45-50/105，与数据量无关。**（这个判断来自计划文档 1.3 节，现在被证实）

### 我之前说错了「架构更精巧」

文档里写过：

> 33.37M 是 minimind-3 的 52%，架构更精巧。

**这是错的。** 实际配置：

| 项 | minimind-3 | 我们 | 倍数 |
|---|---|---|---|
| hidden | 768 | 512 | **0.67×** |
| head_dim | 96 | 64 | **0.67×** |
| FFN | 2432 | 1664 | 0.68× |
| 每层参数 | 7.37M | **3.34M** | **0.45×** |
| FFN/hidden | 3.17 | 3.25 | 1.03× |

**唯一优势是 FFN/hidden 高 3%，可忽略。其余全是等比缩小。**

### 下一步：转 64M

| 方案 | 做法 | 预期 |
|---|---|---|
| B | v1-64M 架构 + 今天管线 + **SFT 数据混入预训练 10%** | 50-70/105 |
| C | B + 多源数据（CCI3/SkyPile） | 60-74/105 |

**B 的关键思路**：minimind-3 只用 4.7x token 拿到 74 分，可能因为**预训练时就见过对话格式**。我们也该混入。

---

## 云端资产（12GB，持久化）

**`SKL000000/tiny-zh-32m`**
```
ckpt25x/best.pt        133.5 MB   ← SFT 起点
ckpt25x/final.pt       133.5 MB
ckpt25x/last.pt        400.5 MB
ckpt25x/step_16972.pt  400.5 MB
```

**`SKL000000/tiny-zh-32m-data`**
```
raw/sft_zh.jsonl          8.1 GB   270万条纯中文
bin/pretrain_train.bin    2.9 GB
bin/pretrain_val.bin     14.5 MB
tokenizer/tokenizer.json  466 KB
code/*.py                  21 个脚本
raw/dpo.jsonl            53.7 MB
raw/rlaif.jsonl          23.8 MB
logs/train_log_25x.jsonl  36.6 KB
RESUME.md                  5.0 KB
```

---

## 恢复环境（每次开机必做）

```bash
# torch 的 CUDA 库路径（否则 ImportError: libnvJitLink.so.12）
export LD_LIBRARY_PATH=/opt/conda/envs/python35-paddle120-env/lib/python3.10/site-packages/nvidia/nvjitlink/lib:$LD_LIBRARY_PATH

# V100 必须用 fp16（bf16 是软件模拟，慢 3.6 倍）
# 判据：get_device_capability() major >= 8 才有真 bf16
```

**注意**：notebook 里看到的 `Cannot run import torch because of system compatibility`
是 AI Studio 前端拦截，**终端里没有这层拦截**。

---

## 待办清单

### 明天必做
- [ ] 修 `encode_sft_parallel.py` worker 清理
- [ ] ChatML 模板换中文角色词
- [ ] 编码 sft_zh.jsonl
- [ ] SFT 2 epoch
- [ ] 人工判分 21 题
- [ ] 导出 GGUF（f16 + Q4_K_M）

### 之后
- [ ] 转 64M（方案 B）
- [ ] 多源数据（CCI3/SkyPile）
- [ ] SFT 混入预训练

---

## 历史对照

| 模型 | 参数 | val | 21 题 | SFT |
|---|---|---|---|---|
| v1-32M | 31.47M | 2.9548 | 8/105 | ✅ |
| **v2-32M** | **33.37M** | **3.5419** | **8/105** | ❌ |
| v1-64M-v1 | 64.82M | 4.2176 | 19/105 | ✅ |
| v1-64M-v2 | 64.82M | 4.2176 | 42/105 | ✅ |
| minimind-3 | 63.91M | — | 74/105 | ✅ |

**val 不可跨 seq_len 比较**（256 / 768 / 1024）。
