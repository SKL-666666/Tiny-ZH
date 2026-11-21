"""并行编码 pretrain.txt -> uint16 token bin。

为什么需要
----------
build_dataset.py 的 pretrain 模式是单进程流式编码，实测约 9.7e5 token/s。
按 8h 窗口要 18-19 亿 token，单进程要 36 分钟，占掉窗口 7.5%。

fast_encode.py 虽然是 8 进程，但它只吃 parquet，不支持纯文本。
这里补上纯文本的并行路径：按字节切块 -> 多进程各编各的 -> 顺序拼接。

为什么要保序
------------
语料是"pretrain_t2t 60% + SkyPile 30% + CCI3 10%"按配额顺序写出的。
打乱会让 loss 曲线出现阶段跳变，也让 val 集失去代表性。
所以：切块、并行编码、**按原顺序 concat**。

产物（与 build_dataset.py 完全一致，train.py 无需改动）
    bin/pretrain_train.bin
    bin/pretrain_val.bin
    bin/pretrain_meta.json

用法
----
    python3 encode_parallel.py --tokenizer tokenizer/tokenizer.json \
        --src data/pretrain.txt --out-dir bin --workers 4 --val-ratio 0.005
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

EOS_ID = 3
PAD_ID = 0

# 每个 worker 编码一个字节区间，写到独立 part 文件
_WORKER = r'''
import sys, json
import numpy as np
from tokenizers import Tokenizer

tok_path, txt_path, off, end, out_path = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
tok = Tokenizer.from_file(tok_path)
enc_batch = tok.encode_batch
# 全程只开一个二进制句柄，按字节 append。
# 老代码用 np.asarray(buf).tofile(out_path)：tofile 是**覆写**不是追加，
# 每次攒满 400 万 token 落盘都把前面覆盖掉 —— 21 亿字只产出 0.65 亿 token（只剩 4.5%）。
out_f = open(out_path, "wb", buffering=1 << 22)
buf = []
n_tok = 0
BATCH = 2000
lines = []

def flush_lines():
    global buf, n_tok, lines
    if not lines:
        return
    for e in enc_batch(lines, add_special_tokens=False):
        ids = e.ids
        if ids:
            buf.extend(ids)
            buf.append(3)     # EOS
    lines = []
    if len(buf) >= 4_000_000:
        out_f.write(np.asarray(buf, dtype=np.uint16).tobytes())
        n_tok += len(buf)
        buf = []

with open(txt_path, "rb") as f:
    f.seek(off)
    if off > 0:
        f.readline()          # 对齐到行首，避免切半个字
    while f.tell() < end:
        raw = f.readline()
        if not raw:
            break
        line = raw.decode("utf-8", "ignore").strip()
        if not line:
            continue
        lines.append(line)
        if len(lines) >= BATCH:
            flush_lines()
    flush_lines()
if buf:
    out_f.write(np.asarray(buf, dtype=np.uint16).tobytes())
    n_tok += len(buf)
out_f.close()
print(json.dumps({"tokens": n_tok}))
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out-dir", default="bin")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--val-ratio", type=float, default=0.005)
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    total_bytes = os.path.getsize(a.src)
    print(f"[encode] {a.src} {total_bytes/1e9:.2f}GB, {a.workers} 进程")

    # ---- 切块 ----
    chunk = total_bytes // a.workers
    chunks = []
    for i in range(a.workers):
        off = i * chunk
        end = total_bytes if i == a.workers - 1 else (i + 1) * chunk
        chunks.append((off, end))

    # ---- 并行编码（每块先写 .part.append，最后按序合并）----
    t0 = time.time()
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_enc_worker.py")
    with open(script, "w", encoding="utf-8") as f:
        f.write(_WORKER)

    parts = []
    procs = []
    for i, (off, end) in enumerate(chunks):
        p = os.path.join(a.out_dir, f"_part{i:02d}.bin")
        parts.append(p)
        procs.append(subprocess.Popen(
            [sys.executable, script, a.tokenizer, a.src, str(off), str(end), p]))

    try:
        for i, pr in enumerate(procs):
            rc = pr.wait()
            if rc != 0:
                print(f"[FATAL] worker {i} 退出码 {rc}")
                return 1
            sz = os.path.getsize(parts[i]) if os.path.exists(parts[i]) else 0
            print(f"  part{i:02d} {sz/2/1e6:.1f}M token", flush=True)
    finally:
        if os.path.exists(script):
            os.remove(script)

    # ---- 按原顺序合并 ----
    train_path = os.path.join(a.out_dir, "pretrain_train.bin")
    val_path = os.path.join(a.out_dir, "pretrain_val.bin")
    n_total = 0
    with open(train_path, "wb") as fout:
        for p in parts:
            if not os.path.exists(p):
                continue
            with open(p, "rb") as f:
                while True:
                    b = f.read(1 << 24)
                    if not b:
                        break
                    fout.write(b)
                    n_total += len(b) // 2

    # ---- 切验证集：取尾部，和 build_dataset.py 语义一致 ----
    n_val = min(max(int(n_total * a.val_ratio), 200_000), max(int(n_total * 0.05), 1))
    split = n_total - n_val
    if split <= 0:
        print(f"[FATAL] 语料太小 total={n_total}，切不出训练集")
        return 1

    arr = np.memmap(train_path, dtype=np.uint16, mode="r")
    with open(val_path, "wb") as f:
        f.write(arr[split:].tobytes())
    del arr
    # 训练集截掉尾巴（先读到临时再替换，避免边读边写同一文件）
    tmp = train_path + ".cut"
    with open(tmp, "wb") as f:
        with open(train_path, "rb") as g:
            left = split * 2
            while left > 0:
                b = g.read(min(1 << 24, left))
                if not b:
                    break
                f.write(b)
                left -= len(b)
    os.replace(tmp, train_path)

    for p in parts:
        try:
            os.remove(p)
        except OSError:
            pass

    meta = {"train_tokens": int(split), "val_tokens": int(n_val),
            "total_tokens": int(n_total), "workers": a.workers,
            "elapsed_sec": round(time.time() - t0, 1)}
    with open(os.path.join(a.out_dir, "pretrain_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    el = time.time() - t0
    print(f"[done] {n_total/1e8:.2f} 亿 token  train={split:,} val={n_val:,}")
    print(f"       {el/60:.1f}min  {n_total/el/1e3:.0f}k tok/s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
