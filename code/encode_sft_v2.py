"""并行 SFT 编码 v2 —— 修复两个 bug

修复 1：worker 不退出
  原版 pkill 主进程后，48 个 _sft_worker.py 继续跑，抢 CPU 导致训练掉速 30%
  新版：主进程 finally 里 terminate 所有 worker

修复 2：ChatML 模板换中文角色词
  'assistant' → as|sist|ant（3 token，模型没见过）
  '助手'      → 1 token
  模板从 12 tokens 降到 9

产物
  bin/sft_train.bin / sft_val.bin / sft_train_idx.npy / sft_val_idx.npy
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time

WORKER = r'''
import json, sys
import numpy as np
from tokenizers import Tokenizer

tok_path, src, off, nlines, out_bin, out_idx, max_len = (
    sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]),
    sys.argv[5], sys.argv[6], int(sys.argv[7]))

PAD, EOS = 0, 3
ROLE_MAP = {"user": "用户", "assistant": "助手", "system": "系统"}

tok = Tokenizer.from_file(tok_path)
enc = tok.encode

def render(msgs, upto=None):
    parts = []
    msgs2 = msgs if upto is None else msgs[:upto]
    for m in msgs2:
        r = ROLE_MAP.get(m["role"], m["role"])
        parts.append(f"<|im_start|>{r}\n{m['content']}<|im_end|>\n")
    return "".join(parts)

buf = []
idx_rows = []
n_keep = 0
n_read = 0

with open(src, "rb") as f:
    for _ in range(off):
        if not f.readline():
            break
    for i in range(nlines):
        line = f.readline()
        if not line:
            break
        n_read += 1
        try:
            obj = json.loads(line)
        except Exception:
            continue
        conv = obj.get("conversations") or obj.get("messages") or obj.get("conversation")
        if not conv or not isinstance(conv, list):
            continue
        msgs = []
        for t in conv:
            if not isinstance(t, dict):
                continue
            r = t.get("role") or t.get("from")
            c = t.get("content") or t.get("value")
            if r and c:
                if r == "human": r = "user"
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
        if len(fids) > max_len:
            fids = fids[:max_len]
            pid = pid[:max_len]
        if len(fids) <= len(pid) or len(fids) < 10:
            continue
        start = len(buf)
        buf.extend(fids)
        idx_rows.append((start, len(pid), len(fids)))
        n_keep += 1

np.asarray(buf, dtype=np.uint16).tofile(out_bin)
np.asarray(idx_rows, dtype=np.int32).tofile(out_idx)
print(json.dumps({"read": n_read, "keep": n_keep, "tokens": len(buf)}), flush=True)
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out-dir", default="bin")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--val-ratio", type=float, default=0.005)
    ap.add_argument("--max-len", type=int, default=512)
    a = ap.parse_args()

    t0 = time.time()
    os.makedirs(a.out_dir, exist_ok=True)
    src_size = os.path.getsize(a.src)
    print(f"[src] {a.src}  {src_size/1e9:.2f}GB", flush=True)

    print("[count] 统计行数 …", flush=True)
    n_total = 0
    with open(a.src, "rb") as f:
        for _ in f:
            n_total += 1
    print(f"[count] {n_total:,} 行", flush=True)

    script = os.path.join(a.out_dir, "_sft_worker.py")
    with open(script, "w", encoding="utf-8") as f:
        f.write(WORKER)

    n = a.workers
    chunk = (n_total + n - 1) // n
    procs, parts = [], []
    for i in range(n):
        off = i * chunk
        cnt = min(chunk, n_total - off)
        if cnt <= 0:
            break
        pb = os.path.join(a.out_dir, f"_sp{i:03d}.bin")
        pi = os.path.join(a.out_dir, f"_sp{i:03d}.idx")
        parts.append((pb, pi))
        procs.append(subprocess.Popen(
            [sys.executable, script, a.tokenizer, a.src, str(off), str(cnt),
             pb, pi, str(a.max_len)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            start_new_session=True))

    def cleanup(signum=None, frame=None):
        """关键修复：主进程退出时清理所有 worker。"""
        print(f"\n[cleanup] 终止 {len(procs)} 个 worker …", flush=True)
        for pr in procs:
            if pr.poll() is None:
                try:
                    pr.kill()
                except Exception:
                    pass
        for pb, pi in parts:
            for p in (pb, pi):
                try:
                    os.remove(p)
                except OSError:
                    pass
        if signum is not None:
            sys.exit(1)

    signal.signal(signal.SIGINT, cleanup)
    signal.signal(signal.SIGTERM, cleanup)

    try:
        total_tok = total_keep = total_read = 0
        for i, (pr, (pb, pi)) in enumerate(zip(procs, parts)):
            out, err = pr.communicate()
            if pr.returncode != 0:
                print(f"[FATAL] w{i} rc={pr.returncode}: {err[-300:]}", flush=True)
                cleanup()
                return 1
            try:
                st = json.loads(out.strip().splitlines()[-1])
            except Exception:
                print(f"[WARN] w{i} 无输出: {out[-150:]}", flush=True)
                continue
            total_read += st["read"]
            total_keep += st["keep"]
            total_tok += st["tokens"]
            print(f"  w{i:02d} 读{st['read']:>7,} 留{st['keep']:>7,} "
                  f"{st['tokens']/1e6:>6.1f}M tok [{(time.time()-t0):.0f}s]", flush=True)

        print(f"\n[merge] 按序拼接 …", flush=True)
        import numpy as np
        rows_all = []
        offset = 0
        tmpbin = os.path.join(a.out_dir, "_sft_all.bin")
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
                rr = np.fromfile(pi, dtype=np.int32).reshape(-1, 3)
                for s, pl, tl in rr:
                    rows_all.append((s + offset, pl, tl))
                offset += sz // 2

        arr = np.asarray(rows_all, dtype=np.int32)
        n = len(arr)
        n_val = max(int(n * a.val_ratio), 1000)
        split = n - n_val
        if split <= 0:
            print(f"[FATAL] 样本太少 {n}", flush=True)
            cleanup()
            return 1

        train_rows = arr[:split]
        val_rows = arr[split:].copy()
        tr_end = int(train_rows[-1][0] + train_rows[-1][2]) if len(train_rows) else 0

        train_bin = os.path.join(a.out_dir, "sft_train.bin")
        val_bin = os.path.join(a.out_dir, "sft_val.bin")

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

        if len(val_rows):
            val_rows[:, 0] -= tr_end
        train_rows.astype(np.int32).tofile(os.path.join(a.out_dir, "sft_train_idx.npy"))
        val_rows.astype(np.int32).tofile(os.path.join(a.out_dir, "sft_val_idx.npy"))

        os.remove(tmpbin)
        for pb, pi in parts:
            for p in (pb, pi):
                try:
                    os.remove(p)
                except OSError:
                    pass
        try:
            os.remove(script)
        except OSError:
            pass

        el = time.time() - t0
        print(f"\n{'='*58}")
        print(f"读 {total_read:,}  留 {total_keep:,}  样本 {n:,}")
        print(f"train {split:,}  val {n_val:,}")
        print(f"token {total_tok/1e8:.2f} 亿")
        print(f"用时 {el/60:.1f} 分钟")
        for f in (train_bin, val_bin):
            print(f"  {os.path.basename(f)}  {os.path.getsize(f)/1e9:.2f}GB")
        print("=" * 58)
        return 0

    finally:
        # 任何路径退出都清理
        for pr in procs:
            if pr.poll() is None:
                try:
                    pr.kill()
                except Exception:
                    pass


if __name__ == "__main__":
    sys.exit(main())
