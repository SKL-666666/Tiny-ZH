# NOW — 当前进度

> 最后更新：2026-11-29 13:00
> 只记录「此刻在做什么」，历史见各级 README

---

## 当前状态：**33M 完成 SFT，48/105**

| 阶段 | 结果 |
|---|---|
| 预训练 25x | 8.33 亿 token，**val 3.5419** |
| SFT | 252 万条，10.91 亿 token，55.9 分钟 |
| **SFT best val** | **1.9806**（改善 44%） |
| **21 题人工判分** | **48/105（45.7%）** |

**用一半参数（33.37M vs 64.82M）超过 v1-64M 的 42 分。**

---

## 三个已知问题 + 解法

| 问题 | 实例 | 解法 | 状态 |
|---|---|---|---|
| **身份错乱** | `你是谁？` → `我是阿里云的AI助手` | **CLI 层过滤**（检测到"阿里云/通义千问/Qwen"就替换） | ⬜ 待做 |
| **复读** | `早上好！早上好！早上好！...` 复读 0.79 | 推理时分级 no_repeat_ngram | ⬜ 待做 |
| **英文残留** | 4/21 条含 `AI`/`Weather.com` | 纯中文 token 屏蔽（1757 个） | ⬜ 待做 |

**三者叠加预期：48 → 55-58 分。**

---

## 失败记录：身份修正（已回滚）

**做法**：483 条身份数据 × 259 次重复（4.7% 占比），lr 2e-5，续训 743 步。

**结果**：
- ✅ 学会否定（`不是，我是阿里云的`）
- ❌ 没学会自称 Tiny-ZH（`我是 自然语言的助手，不是"谁"`）
- ❌ 副作用：输出破碎

**根因**：lr 太低 + 占比太低 + 步数太少，建立不了新关联。

**决策**：`out/sft_id/` 已移到 `out/_abandoned_sft_id/`，正式产物用 `out/sft/best.pt`。

---

## 下一步（按优先级）

### 1. 实现推理层三件套（0 成本，立即可做）

```python
# a) 身份过滤
BAD = ["阿里云", "通义千问", "Qwen", "Alibaba", "minimind"]
if any(p in out for p in BAD):
    out = "我是 Tiny-ZH，一个 3300 万参数的中文小模型。"

# b) 纯中文屏蔽
allow = [id where decode 含汉字 或 纯标点]   # 4643/6400
logits += mask where mask[allow]=0 else -inf

# c) 分级 no_repeat_ngram
for k in (5,4,3):
    if 重复率>0.7: cur_ng = k
```

**参考实现**：`code/gen_zh_v2.py`（已写好并验证）

### 2. 重新评测（5 分钟）

预期 55-58/105。

### 3. 导出 GGUF（10 分钟）

```bash
python3 export_gguf.py \
  --state out/sft/best.pt \
  --tokenizer tokenizer \
  --out out/tiny-zh-33m-f16.gguf \
  --outtype f16 --name tiny-zh-33m
```

量化 Q4_K_M（需 `llama_cpp`，当前未装）。

### 4. 上传云端（5 分钟）

---

## 云端资产（14GB，全部持久化）

**`SKL000000/tiny-zh-32m`**
```
ckpt25x/best.pt          133.5 MB   预训练 val 3.5419
ckpt25x/final.pt         133.5 MB
ckpt25x/last.pt          400.5 MB
ckpt25x/step_16972.pt    400.5 MB
sft/best.pt              133.5 MB   ★ SFT val 1.9806，48/105
sft/final.pt             133.5 MB
sft/last.pt              400.5 MB
sft/step_10225.pt        400.5 MB
```

**`SKL000000/tiny-zh-32m-data`**
```
raw/sft_zh.jsonl             8.1 GB   270万条纯中文
bin/pretrain_train.bin       2.9 GB
bin/sft_train.bin            2.1 GB   SFT 编码产物（省 22 分钟）
bin/sft_train_idx.npy         30 MB
bin/pretrain_val.bin        14.5 MB
tokenizer/                   466 KB
code/*.py                     22 个
raw/dpo.jsonl               53.7 MB
raw/rlaif.jsonl             23.8 MB
logs/train_log_25x.jsonl
logs/train_log_sft.jsonl
```

---

## 恢复环境（每次开机必做）

```bash
# torch 的 CUDA 库（否则 ImportError: libnvJitLink.so.12）
export LD_LIBRARY_PATH=/opt/conda/envs/python35-paddle120-env/lib/python3.10/site-packages/nvidia/nvjitlink/lib:$LD_LIBRARY_PATH

# V100 必须 fp16（cap (7,0)，bf16 是软件模拟，慢 3.6 倍）
```

**注意**：notebook 里的 `Cannot run import torch because of system compatibility`
是 AI Studio 前端拦截，**终端里没有**。

---

## 历史对照

| 模型 | 参数 | val | 21 题 | SFT |
|---|---|---|---|---|
| v1-32M | 31.47M | 2.9548 | 8/105 | ✅ 12.1万条 |
| **v2-33.37M** | **33.37M** | **1.9806** | **48/105** | ✅ 252万条 |
| v1-64M-v1 | 64.82M | 4.2176 | 19/105 | ✅ ShareGPT |
| v1-64M-v2 | 64.82M | 1.7856 | 42/105 | ✅ minimind |
| minimind-3 | 63.91M | — | 74/105 | ✅ |

**val 不可跨 seq_len 比较**（v1-32M 是 256，v1-64M 是 1024，我们 768）。

---

## 33M 上限的最终判断

| 判断 | 状态 |
|---|---|
| 33M 能做到 45-50 分 | ✅ **证实**（48 分） |
| 用一半参数超过 64M | ✅ **证实**（48 vs 42） |
| 接近 minimind-3 的 74 | ❌ **不可能**（差 26 分） |

**原因**：每层参数 3.34M vs 7.37M（0.45x），FFN 知识容量 2.56M vs 5.60M（0.46x）。

**想上 70 必须换 64M。**

---

## 待办清单

### 今天剩余
- [ ] 实现推理层三件套
- [ ] 重新评测（目标 55-58）
- [ ] 导出 GGUF f16
- [ ] 上传云端

### 之后
- [ ] Q4_K_M 量化（需装 llama_cpp）
- [ ] 21 题四个模型横向对比
- [ ] 尝试 64M（v1 架构 + 今天管线）
