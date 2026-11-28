#!/usr/bin/env python3
"""并行 SFT 编码：多进程按行区间切分 -> 各自编码 -> 按序拼接

为什么需要
----------
build_dataset.py 的 SFT 模式是单进程，14.10GB 要 40 分钟。
64 核并行按行切分，每进程编码一段，最后按顺序拼接（保证不打乱）。

关键：SFT 的 loss mask
---------------------
每个样本 = prompt + answer。
  user 部分   -> label = -100（不算 loss）
  assistant   -> label = 真实 token（算 loss）
如果 user 部分也算 loss，模型会学着"生成用户提问"，效果严重变差。

产物（与 build_dataset.py 完全兼容）
    bin/sft_train.bin
    bin/sft_val.bin
    bin/sft_train_idx.npy   (start, prompt_len, total_len)
    bin/sft_val_idx.npy
"""
import argparse
import json
import os
import subprocess
import sys
import time

PAD_ID, EOS_ID = 0, 3
BOS_ID = 2


def render_prompt(messages):
    """只渲染到 assistant 之前（prompt 部分）。"""
    parts = []
    for m in messages[:-1]:
        parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
    return "".join(parts)


def render_full(messages):
    parts = []
    for m in messages:
        parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
    return "".join(parts)


WORKER = r'''
import json, sys
import numpy as np
from tokenizers import Tokenizer

tok_path, src, off, nlines, out_bin, out_idx = (
    sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]),
    sys.argv[5], sys.argv[6])

PAD, EOS = 0, 3
MAX_LEN = 512

tok = Tokenizer.from_file(tok_path)
enc = tok.encode

def render(messages, upto=None):
    parts = []
    msgs = messages if upto is None else messages[:upto]
    for m in msgs:
        parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
    return "".join(parts)

buf = []
idx_rows = []
n_keep = 0
with open(src, "rb") as f:
    for _ in range(off):
        if not f.readline():
            break
    for i in range(nlines):
        line = f.readline()
        if not line:
            break
        try:
            obj = json.loads(line)
        except Exception:
            continue
        conv = obj.get("conversations") or obj.get("messages") or obj.get("conversation")
        if not conv or not isinstance(conv, list):
            continue
        # 统一成 [{"role","content"}]
        msgs = []
        for t in conv:
            if not isinstance(t, dict):
                continue
            r = t.get("role") or t.get("from")
            c = t.get("content") or t.get("value")
            if r and c:
                if r in ("human",): r = "user"
                if r in ("gpt", "bot"): r = "assistant"
                msgs.append({"role": r, "content": str(c)})
        if len(msgs) < 2:
            continue
        if msgs[0]["role"] != "user" or msgs[-1]["role"] != "assistant":
            continue

        prompt = render(msgs, upto=len(msgs) - 1)
        full = render(msgs)
        pid = enc(prompt).ids
        fids = enc(full).ids
        if len(fids) > MAX_LEN:
            fids = fids[:MAX_LEN]
            pid = pid[:MAX_LEN]
        if len(fids) <= len(pid) or len(fids) < 10:
            continue
        start = len(buf)
        buf.extend(fids)
        idx_rows.append((start, len(pid), len(fids)))
        n_keep += 1

arr = np.asarray(buf, dtype=np.uint16)
arr.tofile(out_bin)
np.asarray(idx_rows, dtype=np.int32).tofile(out_idx)
print(json.dumps({"keep": n_keep, "tokens": len(buf)}))
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out-dir", default="bin")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--val-ratio", type=float, default=0.005)
    a = ap.parse_args()

    t0 = time.time()
    os.makedirs(a.out_dir, exist_ok=True)

    # 先数总行数
    print(f"[count] 统计行数 …", flush=True)
    n_total = 0
    with open(a.src, "rb") as f:
        for _ in f:
            n_total += 1
    print(f"[count] {n_total:,} 行  {os.path.getsize(a.src)/1e9:.2f}GB", flush=True)

    script = os.path.join(a.out_dir, "_sft_worker.py")
    with open(script, "w", encoding="utf-8") as f:
        f.write(WORKER)

    chunk = (n_total + a.workers - 1) // a.workers
    procs, parts = [], []
    for i in range(a.workers):
        off = i * chunk
        n = min(chunk, n_total - off)
        if n <= 0:
            break
        pb = os.path.join(a.out_dir, f"_sp{i:03d}.bin")
        pi = os.path.join(a.out_dir, f"_sp{i:03d}.idx")
        parts.append((pb, pi))
        procs.append(subprocess.Popen(
            [sys.executable, script, a.tokenizer, a.src, str(off), str(n), pb, pi],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))

    total_tok = total_keep = 0
    for i, (pr, (pb, pi)) in enumerate(zip(procs, parts)):
        out, err = pr.communicate()
        if pr.returncode != 0:
            print(f"[FATAL] w{i}: {err[-300:]}"); return 1
        try:
            st = json.loads(out.strip().splitlines()[-1])
        except Exception:
            print(f"[WARN] w{i} 无输出"); continue
        total_tok += st["tokens"]; total_keep += st["keep"]
        print(f"  w{i:02d} 留{st['keep']:>7,} 条 {st['tokens']/1e6:>7.1f}M tok "
              f"[{(time.time()-t0):.0f}s]", flush=True)

    # 按序拼接
    print(f"\n[merge] 按序拼接 …", flush=True)
    train_bin = os.path.join(a.out_dir, "sft_train.bin")
    val_bin = os.path.join(a.out_dir, "sft_val.bin")
    train_idx = os.path.join(a.out_dir, "sft_train_idx.npy")
    val_idx = os.path.join(a.out_dir, "sft_val_idx.npy")

    all_idx = []
    offset = 0
    tmpbin = train_bin + ".all"
    with open(tmpbin, "wb") as w:
        for pb, pi in parts:
            if not os.path.exists(pb):
                continue
            sz = os.path.getsize(pb)
            with open(pb, "rb") as r:
                while True:
                    b = r.read(1 << 22)
                    if not b:
                        break
                    w.write(b)
            import numpy as np
            rows = np.fromfile(pi, dtype=np.int32).reshape(-1, 3)
            for s, pl, tl in rows:
                all_idx.append((s + offset, pl, tl))
            offset += sz // 2

    import numpy as np
    all_arr = np.asarray(all_idx, dtype=np.int32)
    n = len(all_arr)
    n_val = max(int(n * a.val_ratio), 1000)
    split = n - n_val
    if split <= 0:
        print(f"[FATAL] 样本太少 {n}"); return 1

    # 训练集
    train_rows = all_arr[:split]
    val_rows = all_arr[split:]
    # 按字节切
    tr_end = train_rows[-1][0] + train_rows[-1][2] if len(train_rows) else 0
    with open(train_bin, "wb") as w:
        with open(tmpbin, "rb") as r:
            left = tr_end * 2
            while left > 0:
                b = r.read(min(1 << 22, left))
                if not b:
                    break
                w.write(b)
                left -= len(b)
    with open(val_bin, "wb") as w:
        with open(tmpbin, "rb") as r:
            r.seek(tr_end * 2)
            while True:
                b = r.read(1 << 22)
                if not b:
                    break
                w.write(b)

    # idx 重算偏移（val 要减去 tr_end）
    val_rows2 = val_rows.copy()
    if len(val_rows2):
        val_rows2[:, 0] -= tr_end
    train_rows.astype(np.int32).tofile(train_idx)
    val_rows2.astype(np.int32).tofile(val_idx)

    os.remove(tmpbin)
    for pb, pi in parts:
        for p in (pb, pi):
            try:
                os.remove(p)
            except OSError:
                pass

    el = time.time() - t0
    print(f"\n{'='*58}")
    print(f"样本 {n:,}  train {split:,}  val {n_val:,}")
    print(f"token {offset/1e8:.2f} 亿")
    print(f"用时 {el/60:.1f} 分钟")
    print(f"  {train_bin}  {os.path.getsize(train_bin)/1e9:.2f}GB")
    print(f"  {val_bin}  {os.path.getsize(val_bin)/1e6:.0f}MB")
    print("=" * 58)
    return 0


if __name__ == "__main__":
    sys.exit(main())
