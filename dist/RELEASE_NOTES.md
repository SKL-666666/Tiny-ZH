## 先读：不加参数会觉得模型很烂

直接 `llama-cli -m` 会得到 **空回答 / 满屏英文 / 重复句**。缺三层推理约束：

| 约束 | 不加的后果 | 加什么 |
|---|---|---|
| EOS 抑制 | 20 题里 4 题空回答，lit-01 在 5 套参数下全空 | `logit_bias {"3": false}` |
| 英文 token 屏蔽 | lit-01 整段英文 ascii=1.00 | 屏蔽 1142 个英文 token |
| 重复抑制 | 平均 4-gram 重复 5.45/题 | rep 1.25 + dry 1.2 + repeat_last_n 96 |

全上之后：0 空答、ASCII 0.000、平均重复 3.90、20 题 32 分。

## 实测（20 题自造集，满分 100）

| 模型 | 参数量 | 分数 |
|---|---|---|
| **Tiny-ZH 33.37M f16** | 33.37M | **32** |
| minimind-3 f16 | 63.91M | 31 |
| MiniMind2-Small | 25.56M | 26 |

用 52% 的参数打平 minimind-3。

## 文件

- `tiny-zh-33m-sft-f16.gguf` — 73,564,448 B，md5 `d5f422d2f07d77067205a4a7b3098bc6`
- `en_logit_bias.json` — 1142 个英文 token id
- `tokenizer.json` — vocab 6400
- `client.py` — 参数已内置，直接可用

## 没有 Q4 版本

33M 不适合 4-bit 量化，实测掉 7–11 分。原因：

1. tied embedding 导致输出层也被压成 q4_K，直接决定 token 选择
2. logits 极陡（f16 top1 80.25%，7B 级通常 40–60%），没有纠错余量
3. PPL f16 2.4318 → Q4 2.5580（+5.19%），7B 上 Q4 通常只 +0.5–1.5%

要省内存请用 Q5_K_M / Q6_K。

## 镜像

魔搭 `release/` 目录：https://modelscope.cn/datasets/SKL000000/tiny-zh-32m
