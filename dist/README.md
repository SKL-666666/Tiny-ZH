# Tiny-ZH 33.37M — GGUF 发布

## ⚠️ 先读这一段，否则你会觉得模型很烂

**直接 `llama-cli -m tiny-zh-33m-sft-f16.gguf` 出来的东西是垃圾：空回答、满屏英文、同一句重复十几遍。**

这不是模型坏了。是**三个必须在推理时施加的约束没加上**：

| 约束 | 不加的后果 | 加什么 |
|---|---|---|
| EOS 抑制 | 20 题里 4 题直接空回答（`lit-01` 在 5 套参数下**全空**） | `logit_bias {"3": false}` |
| 英文 token 屏蔽 | `lit-01` 整段英文（`ascii_ratio=1.00`），`logic-02` 混入 59% 英文 | `logit_bias` 屏蔽 1142 个英文 token（见 `en_logit_bias.json`） |
| 重复抑制 | 平均 4-gram 重复 5.45 次/题 | `repeat_penalty 1.25` + `dry_multiplier 1.2` + `repeat_last_n 96` |

三层全上之后：**0 空答、ASCII 0.000、平均重复 3.25、20 题 32 分**（满分 100）。
不加的话同一份权重是「4 空答 + 英文 + 乱码」。

**直接用 `scripts/client.py`，参数已经内置。**

---

## 文件

| 文件 | 大小 | 说明 |
|---|---|---|
| `tiny-zh-33m-sft-f16.gguf` | 73,564,448 B | f16，推荐。md5 `d5f422d2f07d77067205a4a7b3098bc6` |
| `tiny-zh-33m-sft-Q4_K_M.gguf` | 24,471,904 B | Q4_K_M，省内存。md5 `36fd0f84d935b8c29d0387909d9a0be8` |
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
python scripts/client.py http://127.0.0.1:8080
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
LLAMA_SERVER=/path/to/llama-server ./scripts/serve_prod.sh f16 8080
```

---

## 实测结果（20 题自造集，满分 100）

| 项目 | 分数 |
|---|---|
| **Tiny-ZH 33.37M f16** | **32 / 100** |
| minimind-3 63.91M f16 | 31 / 100 |

分领域：聊天 18/40、文学 4/15、常识 3/15、逻辑 1/15、数学 0/10、代码 0/5。

**用 52% 的参数（33.37M vs 63.91M）打平 minimind-3。**
这个量级的模型数学和代码基本是 0，不要指望。

---

## 它做不到什么

诚实说清楚，避免你浪费时间：

- **数学**：两位数加减都会算错（`200×0.8` 答 540，`15-3+7` 答 54）
- **代码**：写不出可运行的函数，会输出乱码符号
- **逻辑推理**：三段论、数列找规律基本全错
- **事实问答**：会编造（"李白 1891-1984 年"、"光年是每小时 644 公里"）
- **长文本**：`n_predict` 超过 200 后重复明显上升

它擅长的是**中文流畅度**：日常对话语感、句子通顺度、书面语表达，这些在 33M 量级上算好的。
