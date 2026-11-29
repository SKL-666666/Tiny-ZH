#!/usr/bin/env bash
# Tiny-ZH 33M 生产部署脚本（仅 f16）
#
# 为什么必须用这个脚本，不能直接 llama-cli -m xxx.gguf
# --------------------------------------------------
# 直接跑会得到「空回答 / 满屏英文 / 同一句重复十几遍」，这不是模型坏了，
# 是三个必须在推理时施加的约束没有施加：
#
#   1. EOS 抑制     SFT 后模型给 <|im_end|> 的分概率高达 0.6~0.7。
#                   不加 bias 时它张口就输出句号，表现为「空回答」。
#                   实测 20 题里 4 题直接空（lit-01 在 5 套参数下全空）。
#
#   2. 英文 token 屏蔽  词表 6400 里有 1142 个英文 token。预训练语料里
#                   英文占比太低，模型没学好，一旦选中就往外崩英文
#                   （实测 lit-01 整段 ascii_ratio=1.00 全英文）。
#
#   3. 重复抑制     rep 1.15 + dry 0.8 下平均 4-gram 重复 5.45 次/题。
#                   调到 rep 1.25 + dry 1.2 + repeat_last_n 96 降到 3.90。
#
# 三层一起上，20 题从「4 空答 + 英文 + 乱码」变成「0 空答 + ASCII 0.000」。
#
# 关于量化
# --------
# 本模型不发布 Q4。33M 尺度上 4-bit 量化掉 7~11 分，原因是 tied embedding
# 让输出层也被压成 q4_K，而 logits 又极陡（top1 80.25%）没有纠错余量。
# 要省内存请用 Q5_K_M / Q6_K，不要用 Q4。
#
# 使用
# ----
#   ./serve_prod.sh              # 默认端口 8080
#   ./serve_prod.sh 8081         # 指定端口
#
set -euo pipefail

PORT="${1:-8080}"
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL="$DIR/tiny-zh-33m-sft-f16.gguf"

if [ ! -f "$MODEL" ]; then
  # 兼容从仓库 scripts/ 目录跑的情况
  MODEL="$DIR/../dist/tiny-zh-33m-sft-f16.gguf"
fi
if [ ! -f "$MODEL" ]; then
  echo "找不到 tiny-zh-33m-sft-f16.gguf，请与本脚本放在同一目录"
  exit 1
fi

LLAMA_SERVER="${LLAMA_SERVER:-llama-server}"
if ! command -v "$LLAMA_SERVER" >/dev/null 2>&1; then
  echo "找不到 llama-server，请设置 LLAMA_SERVER=/path/to/llama-server"
  exit 1
fi

echo "模型: $MODEL"
echo "端口: $PORT"
echo
echo "启动后请务必带上下面的参数发请求（见 client.py）："
cat <<'JSON'
{
  "temperature": 0.7, "top_p": 0.9, "top_k": 40,
  "repeat_penalty": 1.25, "repeat_last_n": 96,
  "dry_multiplier": 1.2, "dry_base": 1.75, "dry_allowed_length": 2,
  "n_predict": 160,
  "stop": ["<|im_end|>", "<|im_start|>"],
  "logit_bias": { "<1142个英文token>": false, "3": false }
}
JSON
echo

exec "$LLAMA_SERVER" -m "$MODEL" \
  --host 127.0.0.1 --port "$PORT" \
  -c 4096 -t "$(nproc 2>/dev/null || echo 8)" \
  --parallel 4 --no-webui
