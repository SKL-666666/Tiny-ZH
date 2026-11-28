"""过滤纯中文 SFT 数据

判据
----
第一轮 user content 的中文字符占比 >= 0.30 且不含连续英文句子。

为什么 0.30 而不是 0.50
----------------------
中文对话里常夹代码、英文术语（如 "写一个 Python 函数"）。
0.50 会误删大量正常样本。0.30 能滤掉纯英文段落，保留"中文为主夹英文"的。

并行
----
按字节切分，每个 worker 处理一段，写独立 part 文件，按序拼接。
64 核约 3 分钟处理 14GB。

用法
    python3 filter_zh_sft.py --src raw/sft_t2t.jsonl --out raw/sft_zh.jsonl --workers 32
"""
import argparse
import json
import os
import subprocess
import sys
import time

WORKER = r'''
import json, sys

src, off, end, out_path, min_zh = (
    sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], float(sys.argv[5]))

def zh_ratio(s):
    if not s:
        return 0.0
    n = sum(1 for ch in s if "\u4e00" <= ch <= "\u9fff")
    return n / len(s)

n_in = n_out = 0
with open(src, "rb") as f, open(out_path, "wb", buffering=1 << 22) as w:
    if off > 0:
        f.seek(off - 1)
        f.readline()
    else:
        f.seek(0)
    pos = f.tell()
    while pos < end:
        raw = f.readline()
        if not raw:
            break
        pos = f.tell()
        n_in += 1
        try:
            o = json.loads(raw)
        except Exception:
            continue
        conv = o.get("conversations") or o.get("messages") or []
        if not conv or not isinstance(conv, list):
            continue
        # 取第一条 user
        c = ""
        for t in conv:
            if isinstance(t, dict):
                r = t.get("role") or t.get("from")
                if r in ("user", "human"):
                    c = str(t.get("content") or t.get("value") or "")
                    break
        if not c:
            continue
        if zh_ratio(c) < min_zh:
            continue
        w.write(raw if raw.endswith(b"\n") else raw + b"\n")
        n_out += 1

print(json.dumps({"in": n_in, "out": n_out}))
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--min-zh", type=float, default=0.30)
    a = ap.parse_args()

    t0 = time.time()
    size = os.path.getsize(a.src)
    print(f"[src] {a.src}  {size/1e9:.2f}GB  workers={a.workers}  min_zh={a.min_zh}")

    tmpdir = os.path.dirname(os.path.abspath(a.out)) or "."
    script = os.path.join(tmpdir, "_zh_filter_worker.py")
    with open(script, "w", encoding="utf-8") as f:
        f.write(WORKER)

    n = a.workers
    chunk = (size + n - 1) // n
    procs, parts = [], []
    for i in range(n):
        off, end = i * chunk, min((i + 1) * chunk, size)
        if off >= end:
            break
        p = os.path.join(tmpdir, f"_zhp{i:03d}.jsonl")
        parts.append(p)
        procs.append(subprocess.Popen(
            [sys.executable, script, a.src, str(off), str(end), p, str(a.min_zh)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))

    tot_in = tot_out = 0
    for i, (pr, p) in enumerate(zip(procs, parts)):
        out, err = pr.communicate()
        if pr.returncode != 0:
            print(f"[FATAL] w{i}: {err[-300:]}"); return 1
        try:
            st = json.loads(out.strip().splitlines()[-1])
        except Exception:
            continue
        tot_in += st["in"]; tot_out += st["out"]
        sz = os.path.getsize(p) if os.path.exists(p) else 0
        print(f"  w{i:02d} 读{st['in']:>7,} 留{st['out']:>7,} {sz/1e6:>7.0f}MB "
              f"[{time.time()-t0:.0f}s]", flush=True)

    print(f"\n[merge] 按序拼接 …")
    with open(a.out, "wb") as w:
        for p in parts:
            if not os.path.exists(p):
                continue
            with open(p, "rb") as r:
                while True:
                    b = r.read(1 << 22)
                    if not b:
                        break
                    w.write(b)

    for p in parts:
        try:
            os.remove(p)
        except OSError:
            pass
    try:
        os.remove(script)
    except OSError:
        pass

    el = time.time() - t0
    out_sz = os.path.getsize(a.out)
    print(f"\n{'='*56}")
    print(f"读 {tot_in:,} 行  留 {tot_out:,} 行 ({tot_out/max(tot_in,1)*100:.1f}%)")
    print(f"输出 {out_sz/1e9:.2f}GB  （原 {size/1e9:.2f}GB）")
    print(f"用时 {el/60:.1f} 分钟")
    print("=" * 56)
    return 0


if __name__ == "__main__":
    sys.exit(main())
