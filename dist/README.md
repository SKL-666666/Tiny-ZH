# Tiny-ZH 33.37M — GGUF 发布

## ⚠️ 先读这一段，否则你会觉得模型很烂

**直接 `llama-cli -m tiny-zh-33m-sft-f16.gguf` 出来的东西是垃圾：空回答、满屏英文、同一句重复十几遍。**

这不是模型坏了。是**三个必须在推理时施加的约束没加上**：

| 约束 | 不加的后果 | 加什么 |
|---|---|---|
| EOS 抑制 | 20 题里 4 题直接空回答（`lit-01` 在 5 套参数下**全空**） | `logit_bias {"3": false}` |
| 英文 token 屏蔽 | `lit-01` 整段英文（`ascii_ratio=1.00`），`logic-02` 混入 59% 英文 | `logit_bias` 屏蔽 1142 个英文 token（见 `en_logit_bias.json`） |
| 重复抑制 | 平均 4-gram 重复 5.45 次/题 | `repeat_penalty 1.25` + `dry_multiplier 1.2` + `repeat_last_n 96` |

三层全上之后：**0 空答、ASCII 0.000、平均重复 3.90、20 题 32 分**（满分 100）。

**直接用 `client.py`，参数已经内置。**

---

## 文件

| 文件 | 大小 | 说明 |
|---|---|---|
| `tiny-zh-33m-sft-f16.gguf` | 73,564,448 B | md5 `d5f422d2f07d77067205a4a7b3098bc6` |
| `en_logit_bias.json` | 16,939 B | 1142 个英文 token 的 id，格式 `{"36": false, ...}` |
| `tokenizer.json` | 466,358 B | ByteLevel BPE，vocab 6400 |

## 架构

```
decoder-only Llama 同构，无 transformers 依赖
hidden 512 / layers 9 / heads 8 / kv_heads 4 / head_dim 64
FFN 1664 (3.25×) / seq 1024 / rope_theta 1e6 / tied embedding
vocab 6400 / 参数 33,367,552
```

---

## 三条路，选一条

### A. Python 客户端（最省事）

```bash
llama-server -m tiny-zh-33m-sft-f16.gguf --port 8080 -c 4096 --parallel 4
python client.py http://127.0.0.1:8080
```

### B. 自己发 HTTP 请求

```bash
curl http://127.0.0.1:8080/completion -d '{
  "prompt": "<|im_start|>user\n你好<|im_end|>\n<|im_start|>assistant\n",
  "temperature": 0.7, "top_p": 0.9, "top_k": 40,
  "repeat_penalty": 1.25, "repeat_last_n": 96,
  "dry_multiplier": 1.2, "dry_base": 1.75, "dry_allowed_length": 2,
  "n_predict": 160,
  "stop": ["<|im_end|>", "<|im_start|>"],
  "logit_bias": {"3": false, "36": false, "37": false}
}'
```

`logit_bias` 要把 `en_logit_bias.json` 的全部键都带上（1142 个），上面只写了 3 个作示意。

### C. 完整 Serve 脚本

```bash
LLAMA_SERVER=/path/to/llama-server ./serve_prod.sh 8080
```

---

## 实测结果（20 题自造集，满分 100）

| 模型 | 参数量 | 分数 |
|---|---|---|
| **Tiny-ZH 33.37M f16** | 33.37M | **32 / 100** |
| minimind-3 f16 | 63.91M | 31 / 100 |
| MiniMind2-Small | 25.56M | 26 / 100 |

分领域：聊天 18/40、文学 4/15、常识 3/15、逻辑 1/15、数学 0/10、代码 0/5。

**用 52% 的参数（33.37M vs 63.91M）打平 minimind-3。**

---

## 为什么没有 Q4 版本

**33M 这个尺度不适合 4-bit 量化，实测掉 7–11 分，不发布。**

原因是三个机制叠加：

1. **输出层被量化**。本模型是 tied embedding，`lm_head` 与 `token_embd` 共用一块张量。Q4_K_M 把它压成 q4_K —— 词表和输出投影双双 4-bit，直接决定每个 token 的选择。常规做法是 output 层保 q6_K/q8_0，但 tied 结构下 llama-quantize 的默认策略没有为它适配。

2. **logits 分布极陡，没有纠错余量**。实测同一位置：f16 的 top1 概率 **80.25%**、熵 1.091；Q4 降到 top1 **74.75%**、熵 1.145（理论上限 8.764）。7B 级模型 top1 通常只有 40–60%，尾部厚，量化抖动很少翻转 argmax。33M 是靠在尖峰上硬撑正确性，尖峰一削平直接错。

3. **容量没有冗余**。相对量化误差对 7B 和 33M 一样（每权重约 ±2–3%），但 33M 的知识余量本来就薄。PPL 实测 f16 **2.4318** → Q4 **2.5580**，+5.19%；7B 上 Q4 通常只 +0.5–1.5%。

任务层面表现（同一套参数、同一份 20 题）：f16 32 分，Q4 21–25 分。Q4 会把「写一句描写秋天的话」答成「(1)（点明场景）(2)（转身）」这类绘图步骤，数学题输出 `\室气体排放量` 之类的乱码 token。

**要省内存就上 Q5_K_M / Q6_K（PPL 损失通常 +2% 以内），不要用 Q4。**

---

## 它做不到什么

诚实说清楚，避免你浪费时间：

- **数学**：两位数加减都会算错（`200×0.8` 答 540，`15-3+7` 答 54）
- **代码**：写不出可运行的函数，会输出乱码符号
- **逻辑推理**：三段论、数列找规律基本全错
- **事实问答**：会编造（"李白 1891-1984 年"、"光年是每小时 644 公里"）
- **长文本**：`n_predict` 超过 200 后重复明显上升

它擅长的是**中文流畅度**：日常对话语感、句子通顺度、书面语表达，这些在 33M 量级上算好的。
