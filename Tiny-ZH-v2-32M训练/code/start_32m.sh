#!/usr/bin/env bash
# Tiny-ZH-33.37M 一键训练（V100 16GB，8 小时窗口）
#
# 为什么是 16GB 而不是 32GB
# -------------------------
# 同级 16 点预算下：
#   V100 32GB  3.0 点/时  ->  5.3 小时
#   V100 16GB  2.0 点/时  ->  8.0 小时
# 33.37M @ seq768/bs32 显存占用约 7-9GB，16GB 充裕。
# 同样点数多出 2.7 小时，纯赚。
#
# 时间账（总 8h = 480min）
# ----------------------
#   环境+下载   15min
#   分词器       6min
#   三源清洗    45min
#   编码         5min（fast_encode 8 进程，4.2M tok/s）
#   烟雾测试     6min（50 步，验证 fp16+GradScaler）
#   SFT 预留    40min
#   ------------------------
#   预训练可用  ≈ 363min = 6.0h
#
# 抗突然关机：四层防护（与 v1 相同，已验证）
#   1. 产物在 /mnt/workspace 持久卷
#   2. checkpoint 原子写 .tmp -> fsync -> rename
#   3. step_NNNN.pt 留最近 3 个，last.pt 硬链接
#   4. checkpoint 记 total_steps，续训沿用，LR 余弦不错位
#
# 用法：
#   bash start_32m.sh                  # 全新开始（已完成的阶段自动跳过）
#   bash start_32m.sh --resume         # 断电后续训
#   HOURS=5.3 bash start_32m.sh        # 32GB 机型用 5.3 小时
#   SKIP_SFT=1 bash start_32m.sh       # 只预训练
set -u

HOURS=${HOURS:-8}
# WORK 自动探测：百度 AI Studio 是 /home/aistudio/work，AutoDL 是 /root/autodl-tmp，
# 老脚本写死的 /mnt/workspace 是阿里 PAI 的路径，这两家都没有。
if [ -z "${WORK:-}" ]; then
    for c in /mnt/workspace /home/aistudio/work /root/autodl-tmp /root /workspace; do
        if [ -d "$c" ] && [ -w "$c" ]; then WORK="$c/tiny-zh-32m"; break; fi
    done
fi
WORK=${WORK:-$PWD/tiny-zh-32m}
CODE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

mkdir -p "$WORK"/{logs,bin,tokenizer,out/pretrain,out/sft,data/raw}
cd "$WORK" || exit 1

export PYTHONIOENCODING=utf-8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export TOKENIZERS_PARALLELISM=true
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}

LOG="$WORK/logs/main.log"
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }

RESUME=""
for a in "$@"; do
    case "$a" in
        --resume) RESUME="--resume" ;;
    esac
done

START_TS=$(date +%s)
DEADLINE=$((START_TS + $(python3 -c "print(int($HOURS*3600))")))
remain() { echo $(( DEADLINE - $(date +%s) )); }
mins()   { echo $(( $(remain) / 60 )); }

log "================================================================"
log "Tiny-ZH-33.37M  |  窗口 ${HOURS}h  |  剩余 $(mins)min"
log "WORK=$WORK"
log "================================================================"
df -h "$WORK" | tail -1 | tee -a "$LOG"

# 把 code 目录同步进来（首次）
if [ "$CODE_DIR" != "$WORK/code" ]; then
    mkdir -p "$WORK/code"
    cp -u "$CODE_DIR"/*.py "$WORK/code/" 2>/dev/null
    [ -f "$CODE_DIR/build_dataset.py" ] || cp -u "$CODE_DIR"/../*.py "$WORK/code/" 2>/dev/null
fi
cd "$WORK/code" || exit 1
log "代码: $(ls *.py | tr '\n' ' ')"

# ---------------- 0. 环境 ----------------
log "---- [0/7] 环境检查 ----"
# ---- 环境自检：分开跑，不吃管道，避免静默失败 ----
if ! python3 - > "$WORK/logs/env.log" 2>&1 <<'PY'
import sys
try:
    import torch, numpy, tokenizers
except ImportError as e:
    print(f"FATAL: 缺依赖 {e.name}"); sys.exit(1)
if not torch.cuda.is_available():
    print("FATAL: GPU 不可用"); sys.exit(1)
p = torch.cuda.get_device_properties(0)
bf16 = torch.cuda.is_bf16_supported()
print(f"torch {torch.__version__}  cuda {torch.version.cuda}")
print(f"GPU {p.name}  {p.total_memory/1e9:.1f}GB  SM{p.multi_processor_count}")
print(f"bf16={bf16} -> {'bf16' if bf16 else 'fp16+GradScaler'}")
if not bf16:
    # V100 必走这条，先单独验证 amp，别到训练第 1 步才炸
    import torch.nn as nn
    lin = nn.Linear(64, 64).cuda()
    sc = torch.amp.GradScaler("cuda", enabled=True)
    opt = torch.optim.AdamW(lin.parameters(), lr=1e-3)
    with torch.autocast("cuda", dtype=torch.float16):
        loss = lin(torch.randn(8, 64, device="cuda")).sum()
    sc.scale(loss).backward(); sc.step(opt); sc.update()
    assert torch.isfinite(loss).item(), "fp16 loss 非有限"
    print("fp16+GradScaler 自检 OK")
PY
then
    cat "$WORK/logs/env.log" | tee -a "$LOG"
    log "[FATAL] 环境检查未通过"; exit 1
fi
cat "$WORK/logs/env.log" | tee -a "$LOG"

# ---------------- 1. 下载 ----------------
log "---- [1/7] 数据下载 ----"
MS=https://www.modelscope.cn/api/v1/datasets
RAW="$WORK/data/raw"

dl() {  # dl <url> <outfile> <理论大小GB>
    local url="$1" out="$2" want="${3:-0}"
    if [ -f "$out" ]; then
        local gb
        gb=$(python3 -c "import os;print(f'{os.path.getsize(\"$out\")/1e9:.2f}')")
        log "  已有 $(basename "$out") ${gb}GB，跳过"
        return 0
    fi
    log "  下载 $(basename "$out") ..."
    if ! python3 smart_dl.py "$url" -o "$out" --ncpu 32 2>&1 | tail -3 | tee -a "$LOG"; then
        log "  [WARN] smart_dl 失败，退回单流 curl"
        curl -L --retry 5 --retry-delay 3 -C - -o "$out" "$url" 2>&1 | tail -2 | tee -a "$LOG"
    fi
}

# pretrain_t2t：下全量 7.89GB。ModelScope 内网 40-47MB/s -> 约 3.5 分钟。
# 不要只取 head：文件有排序，截头会让语料分布偏移。
dl "$MS/gongjy/minimind_dataset/repo?Revision=master&FilePath=pretrain_t2t.jsonl" \
   "$RAW/pretrain_t2t.jsonl" 7.89

# SkyPile 10 片（每片 350MB）。实测合格率 91.6%、均长 1044 字。
# 注意：ModelScope 没有 SkyPile 可用镜像（文件路径 404），只能走 hf-mirror。
# 若百度侧连不上 hf-mirror，跳过即可：prepare_32m 会自动把权重归一化到
# pretrain_t2t + CCI3（23.05+6.66=29.7 亿字 ≈ 19.6 亿 token，8h 需 19.2 亿，够）。
SKY_OK=0
for i in 0000 0001 0002 0003 0004 0005 0006 0007 0008 0009; do
    if dl "https://hf-mirror.com/datasets/Skywork/SkyPile-150B/resolve/main/data/2020-40_zh_head_${i}.jsonl" \
          "$RAW/skypile_${i}.jsonl" 0.35; then
        [ -s "$RAW/skypile_${i}.jsonl" ] && SKY_OK=$((SKY_OK+1))
    fi
done
log "  SkyPile 成功 ${SKY_OK}/10 片"

# CCI3-HQ 2 片（每片 1GB，ModelScope 40-47MB/s -> 约 1min）
# 实测合格率 94.0%、均长 2227 字、0.3330 字/字节 -> 6.66 亿字
for i in 000000 000001; do
    dl "$MS/BAAI/CCI3-HQ/repo?Revision=master&FilePath=data%2Fpart_${i}.jsonl" \
       "$RAW/cci3_${i#00000}.jsonl" 1.0
done

# CCI3-HQ 2 片（每片 1GB，ModelScope 40-47MB/s -> 约 1min）
# 实测合格率 94.0%、均长 2227 字、0.3330 字/字节 -> 6.66 亿字，超 10% 配额（3.6亿）充裕
for i in 000000 000001; do
    dl "$MS/BAAI/CCI3-HQ/repo?Revision=master&FilePath=data%2Fpart_${i}.jsonl" \
       "$RAW/cci3_${i#00000}.jsonl" 1.0
done

log "  原始数据合计 $(du -sh "$RAW" 2>/dev/null | cut -f1) / 剩余 $(mins)min"

# ---------------- 2. 分词器 ----------------
log "---- [2/7] 训练分词器 ----"
TOK="$WORK/tokenizer/tokenizer.json"
if [ -f "$TOK" ]; then
    log "  已存在，跳过"
else
    # 直接喂三源混合体，--max-lines 控制规模（约 30 万行 ≈ 1 亿字，够 6400 词表）
    python3 train_tokenizer.py --data "$RAW"/pretrain_t2t.jsonl "$RAW"/skypile_*.jsonl \
        --max-lines 300000 --out "$WORK/tokenizer" --vocab-size 6400 \
        2>&1 | tail -10 | tee -a "$LOG"
fi
# 三项校验：<|im_end|> 必须是单 token，否则 SFT 全废
[ -f "$TOK" ] || { log "[FATAL] tokenizer.json 未生成"; exit 1; }
python3 check_tokenizer.py --tokenizer "$TOK" --strict 2>&1 | tail -14 | tee -a "$LOG"
[ -f "$TOK" ] && python3 -c "
import json,sys
t=json.load(open('$TOK'))['model']['vocab']
sys.exit(0 if any(k in t for k in ['<|im_end|>']) else 1)" || {
    log "[FATAL] 词表缺 <|im_end|>，停止"; exit 1; }

# ---------------- 3. 清洗 ----------------
log "---- [3/7] 三源清洗 ----"
TXT="$WORK/data/pretrain.txt"
if [ -f "$TXT" ] && [ -f "$WORK/data/pretrain_meta.json" ]; then
    log "  已有 $(python3 -c "import os;print(f'{os.path.getsize(\"$TXT\")/1e9:.2f}')")GB，跳过"
else
    python3 prepare_32m.py --raw-dir "$RAW" --out "$TXT" \
        --meta "$WORK/data/pretrain_meta.json" --target-chars 2800000000 \
        2>&1 | tail -30 | tee -a "$LOG"
fi
[ -s "$TXT" ] || { log "[FATAL] 清洗产物为空"; exit 1; }
log "  正文 $(du -h "$TXT" | cut -f1) / 剩余 $(mins)min"

# ---------------- 4. 编码 ----------------
log "---- [4/7] 编码成 token bin ----"
BIN="$WORK/bin/pretrain_train.bin"
if [ -s "$BIN" ]; then
    log "  已有 $(du -h "$BIN" | cut -f1)，跳过"
else
    # 并行编码。单进程 build_dataset 约 9.7e5 tok/s，18 亿 token 要 31min；
    # 4 进程提到约 4x，压到 8min。产物文件名与 build_dataset 完全一致。
    NW=$(python3 -c "import os;print(max(2,min(8,os.cpu_count() or 4)))")
    python3 encode_parallel.py --tokenizer "$TOK" --src "$TXT" --out-dir "$WORK/bin" \
        --workers "$NW" --val-ratio 0.005 2>&1 | tail -12 | tee -a "$LOG"
fi
[ -s "$BIN" ] || { log "[FATAL] bin 未生成 —— build_dataset 静默失败的经典症状"; exit 1; }
[ -s "$WORK/bin/pretrain_val.bin" ] || { log "[FATAL] val.bin 未生成"; exit 1; }
NT=$(python3 -c "
import os
p='$BIN'
print(f'{os.path.getsize(p)/2/1e8:.2f}')")
log "  token 数 ${NT} 亿 / 剩余 $(mins)min"

# ---------------- 5. 烟雾测试 ----------------
log "---- [5/7] fp16 烟雾测试（50 步）----"
SMOKE="$WORK/out/pretrain/smoke.pt"
if [ -f "$WORK/logs/.smoke_ok" ]; then
    log "  已通过，跳过"
else
    python3 train.py --mode pretrain --data "$WORK/bin" --out "$WORK/out/smoke" \
        --seq-len 768 --micro-batch 32 --grad-accum 2 --lr 8e-4 \
        --max-steps 50 --probe-steps 0 --save-every 50 --log-every 10 \
        2>&1 | tail -14 | tee -a "$LOG"
    # 判定：loss 必须是有限数且下降
    python3 - <<'PY' 2>&1 | tee -a "$LOG" && touch "$WORK/logs/.smoke_ok"
import json, math, sys, os
p = "out/smoke/train_log.jsonl"
if not os.path.exists(p):
    print("  [FAIL] 没有日志，训练没跑起来"); sys.exit(1)
rows = [json.loads(l) for l in open(p) if '"loss"' in l]
if not rows:
    print("  [FAIL] 日志无 loss 记录"); sys.exit(1)
ls = [r["loss"] for r in rows]
print(f"  50 步 loss: {ls[0]:.4f} -> {ls[-1]:.4f}")
if not all(math.isfinite(x) for x in ls):
    print("  [FAIL] 出现 nan/inf —— fp16 溢出，改 --dtype fp32 或降 lr"); sys.exit(1)
if ls[-1] > ls[0]:
    print("  [WARN] loss 未下降，可能 lr 过大；继续但盯前 500 步")
print("  [OK] fp16 路径可用")
PY
    [ -f "$WORK/logs/.smoke_ok" ] || { log "[FATAL] 烟雾测试失败，停止"; exit 1; }
fi
rm -rf "$WORK/out/smoke"
log "  剩余 $(mins)min"

# ---------------- 6. 预训练 ----------------
log "---- [6/7] 预训练 ----"
# 预算 = 剩余 - SFT 预留 - 导出预留
if [ "${SKIP_SFT:-0}" = "1" ]; then RESERVE=300; else RESERVE=2700; fi
BUDGET=$(( $(remain) - RESERVE ))
[ "$BUDGET" -lt 1800 ] && { log "[WARN] 只剩 $((BUDGET/60))min 给预训练"; }
log "  预算 $((BUDGET/60))min（预留 $((RESERVE/60))min 给 SFT/导出）"
# 8h 窗口下 33.37M @ seq768/bs32/accum2 约 90k tok/s
# -> 约 16.6-20.8 亿 token，是 33.37M 参数的 26-32 倍。
# 数据侧已备 16 亿字（约 11 亿 token），训练侧按时间预算跑满即可。

python3 train.py --mode pretrain --data "$WORK/bin" --out "$WORK/out/pretrain" \
    --seq-len 768 --micro-batch 32 --grad-accum 2 --lr 8e-4 \
    --dtype fp16 \
    --time-budget "$BUDGET" --probe-steps 30 \
    --save-every 400 --log-every 50 $RESUME 2>&1 | tee -a "$LOG"

log "  预训练结束，剩余 $(mins)min"

# ---------------- 7. SFT ----------------
if [ "${SKIP_SFT:-0}" != "1" ] && [ "$(remain)" -gt 900 ]; then
    log "---- [7/7] SFT ----"
    SFT_JSON="$RAW/sft_t2t_mini.jsonl"
    if [ ! -f "$SFT_JSON" ]; then
        dl "$MS/gongjy/minimind_dataset/repo?Revision=master&FilePath=sft_t2t_mini.jsonl" \
           "$SFT_JSON" 1.66
    fi
    if [ -s "$SFT_JSON" ]; then
        [ -s "$WORK/bin/sft_train.bin" ] || \
            python3 build_dataset.py --mode sft --tokenizer "$TOK" --src "$SFT_JSON" \
                --out-dir "$WORK/bin" --max-len 512 2>&1 | tail -6 | tee -a "$LOG"
        PICK="$WORK/out/pretrain/best.pt"; [ -f "$PICK" ] || PICK="$WORK/out/pretrain/final.pt"
        python3 train.py --mode sft --init "$PICK" --data "$WORK/bin" --out "$WORK/out/sft" \
            --seq-len 512 --micro-batch 32 --grad-accum 2 --lr 1e-4 --epochs 2 \
            --time-budget $(( $(remain) - 240 )) --save-every 300 --log-every 30 \
            2>&1 | tee -a "$LOG"
    else
        log "  [WARN] SFT 数据缺失，跳过"
    fi
fi

# ---------------- 8. 导出 + 汇总 ----------------
log "---- 导出 GGUF ----"
STATE="$WORK/out/sft/best.pt"
[ -f "$STATE" ] || STATE="$WORK/out/sft/final.pt"
[ -f "$STATE" ] || STATE="$WORK/out/pretrain/best.pt"
[ -f "$STATE" ] || STATE="$WORK/out/pretrain/final.pt"
if [ -f "$STATE" ]; then
    python3 -c "import gguf, llama_cpp" 2>/dev/null || pip install -q gguf llama-cpp-python 2>&1 | tail -2
    python3 export_gguf.py --state "$STATE" --tokenizer "$WORK/tokenizer" \
        --out "$WORK/out/tiny-zh-32m-f16.gguf" --outtype f16 --name tiny-zh-32m \
        2>&1 | tail -8 | tee -a "$LOG"
else
    log "  [WARN] 没有 checkpoint"
fi

log "================================================================"
log "完成 | 总耗时 $(( ($(date +%s)-START_TS)/60 ))min"
ls -lh "$WORK"/out/*.gguf 2>/dev/null | tee -a "$LOG"
python3 - <<'PY' 2>&1 | tee -a "$LOG"
import json, os
for tag, p in (("预训练", "out/pretrain/train_log.jsonl"),
               ("SFT", "out/sft/train_log.jsonl")):
    if not os.path.exists(p):
        continue
    vals = [json.loads(l) for l in open(p) if '"val_loss"' in l]
    if vals:
        best = min(v["val_loss"] for v in vals)
        print(f"  {tag} best val_loss = {best:.4f}  (PPL {2.718281828**best:.1f})")
PY
log "产物: $WORK/out/   日志: $LOG"