"""并行清洗 pretrain_t2t.jsonl -> pretrain.txt（64 核分片）

为什么不用 prepare_32m.py
-------------------------
它是单进程逐行 json.loads + 正则清洗，实测约 3000 行/s。
pretrain_t2t 有 840 万行，单进程要 47 分钟 —— 2.5h 窗口吃不下。
本机 64 核，按字节切块后分片并行，理论上降到 1-3 分钟。

分片策略
--------
按字节区间切。每个 worker 从 off 开始，跳过第一行残片（除非 off==0），
读到 end 附近第一个换行结束。这样每个字节都被恰好一个 worker 覆盖，
顺序拼回即为原文顺序（不打乱，保证 val 集有代表性）。

用法
----
  python3 clean_fast.py --src data/raw/pretrain_t2t.jsonl \
      --out data/pretrain.txt --workers 24 --limit-gb 6
"""
import argparse
import json
import os
import subprocess
import sys
import time

WORKER = r'''
import json, re, sys
from collections import Counter

off, end, src, out_path, min_len, max_len, min_zh = (
    int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4],
    int(sys.argv[5]), int(sys.argv[6]), float(sys.argv[7]))

RE_URL = re.compile(r"(?:https?://|www\.)\S+")
RE_HTML = re.compile(r"<[^>]{1,200}>")
RE_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
RE_SPACE = re.compile(r"[ \t]{2,}")
RE_MULTI_NL = re.compile(r"\n{3,}")
_CJK = r"\u4e00-\u9fff\u3000-\u303f\uff00-\uffef"
RE_CJK_SPACE = re.compile(rf"(?<=[{_CJK}])\s+(?=[{_CJK}])")
RE_CJK_CHAR = re.compile(r"[\u4e00-\u9fff]")
SENT_END = ("\u3002", "\uff01", "\uff1f", ".", "!", "?", "\u2026")

def clean(t):
    t = RE_URL.sub("", t or "")
    t = RE_HTML.sub("", t)
    t = RE_CTRL.sub("", t)
    t = t.replace("\r", "\n")
    t = RE_CJK_SPACE.sub("", t)
    t = RE_SPACE.sub(" ", t)
    t = RE_MULTI_NL.sub("\n\n", t)
    return t.strip()

n_read = n_keep = chars = 0
seen = set()
drop = Counter()

with open(src, "rb") as f, open(out_path, "w", encoding="utf-8", buffering=1 << 20) as w:
    if off > 0:
        f.seek(off - 1)
        f.readline()          # 丢掉跨界残行
    else:
        f.seek(0)
    pos = f.tell()
    while pos < end:
        raw = f.readline()
        if not raw:
            break
        pos = f.tell()
        n_read += 1
        try:
            obj = json.loads(raw)
        except Exception:
            drop["badjson"] += 1
            continue
        t = obj.get("text") if isinstance(obj, dict) else None
        if not t or not isinstance(t, str):
            drop["notext"] += 1
            continue
        s = clean(t)
        n = len(s)
        if n < min_len:
            drop["short"] += 1; continue
        if n > max_len:
            drop["long"] += 1; continue
        zh = len(RE_CJK_CHAR.findall(s)) / n
        if zh < min_zh:
            drop["lowzh"] += 1; continue
        alnum = sum(1 for c in s if c.isascii() and c.isalnum())
        if alnum / n > 0.25:
            drop["ascii"] += 1; continue
        if not any(p in s for p in SENT_END):
            drop["nosent"] += 1; continue
        if Counter(s).most_common(1)[0][1] / n > 0.30:
            drop["repeat"] += 1; continue
        h = hash(s[:64])
        if h in seen:
            drop["dup"] += 1; continue
        seen.add(h)
        w.write(s.replace("\n", " ") + "\n")
        n_keep += 1
        chars += n

print(json.dumps({"read": n_read, "keep": n_keep, "chars": chars,
                  "drop": dict(drop)}, ensure_ascii=False))
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--limit-gb", type=float, default=0, help="0=全量")
    ap.add_argument("--min-len", type=int, default=120)
    ap.add_argument("--max-len", type=int, default=2000)
    ap.add_argument("--min-zh", type=float, default=0.60)
    ap.add_argument("--keep-parts", action="store_true")
    a = ap.parse_args()

    t0 = time.time()
    size = os.path.getsize(a.src)
    total = int(min(size, a.limit_gb * 1e9)) if a.limit_gb > 0 else size
    print(f"src {size/1e9:.2f}GB  处理 {total/1e9:.2f}GB  workers={a.workers}")

    tmpdir = os.path.dirname(os.path.abspath(a.out)) or "."
    os.makedirs(tmpdir, exist_ok=True)
    n = a.workers
    chunk = (total + n - 1) // n

    procs, parts = [], []
    for i in range(n):
        off, end = i * chunk, min((i + 1) * chunk, total)
        if off >= end:
            break
        p = os.path.join(tmpdir, f"_part_{i:03d}.txt")
        parts.append(p)
        cmd = [sys.executable, "-c", WORKER, str(off), str(end), a.src, p,
               str(a.min_len), str(a.max_len), str(a.min_zh)]
        procs.append(subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                      stderr=subprocess.PIPE, text=True))

    tot_keep = tot_chars = tot_read = 0
    drops = {}
    for i, (p, part) in enumerate(zip(procs, parts)):
        out, err = p.communicate()
        if p.returncode != 0:
            print(f"[FATAL] worker {i} rc={p.returncode}: {err[-400:]}")
            return 1
        try:
            st = json.loads(out.strip().splitlines()[-1])
        except Exception:
            print(f"[WARN] worker {i} 输出无法解析: {out[-200:]}")
            continue
        tot_read += st["read"]; tot_keep += st["keep"]; tot_chars += st["chars"]
        for k, v in st["drop"].items():
            drops[k] = drops.get(k, 0) + v
        el = time.time() - t0
        print(f"  w{i:02d} 读{st['read']:>8,} 留{st['keep']:>7,} "
              f"{st['chars']/1e8:>5.2f}亿字  [{el:.0f}s]", flush=True)

    # 按顺序拼接
    print(f"\n拼接 {len(parts)} 份 …")
    with open(a.out, "wb") as w:
        for p in parts:
            with open(p, "rb") as r:
                while True:
                    b = r.read(1 << 22)
                    if not b:
                        break
                    w.write(b)
    if not a.keep_parts:
        for p in parts:
            try:
                os.remove(p)
            except OSError:
                pass

    el = time.time() - t0
    gb = os.path.getsize(a.out) / 1e9
    print(f"\n{'='*58}")
    print(f"读 {tot_read:,} 行  留 {tot_keep:,} 行 ({tot_keep/max(tot_read,1)*100:.1f}%)")
    print(f"正文 {tot_chars/1e8:.2f} 亿字  {gb:.2f}GB")
    print(f"预估 token {tot_chars/1.45/1e8:.2f} 亿（1.45 字/token）")
    print(f"用时 {el/60:.1f} 分钟  产出 {a.out}")
    if drops:
        top = sorted(drops.items(), key=lambda x: -x[1])[:5]
        print("丢弃 top:", ", ".join(f"{k}={v:,}" for k, v in top))
    print("=" * 58)
    return 0


if __name__ == "__main__":
    sys.exit(main())