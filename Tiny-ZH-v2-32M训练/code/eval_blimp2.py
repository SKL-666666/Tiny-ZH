"""ZhoBLiMP / CLiMP 语法评测（正确版：逐对计算）

之前的错误
--------
把 100 对拼成一个文件算总 PPL，用总 PPL 高低判整批 —— 这是错的。
每对必须独立比较。

正确做法
-------
用 llama_cpp 的 logprobs 接口，对每句话算「平均每 token 对数概率」：
    score = sum(logprob) / n_tokens
    score 越高 = 模型认为这句话越自然
判对条件：score(good) > score(bad)

随机基线 50%
"""
import csv
import glob
import json
import os
import sys
import time

import numpy as np

W = "/home/aistudio/work/tz"


def load_zhoblimp():
    pairs = []
    for f in sorted(glob.glob(f"{W}/eval/zhoblimp/*.jsonl")):
        name = os.path.basename(f)[:-6]
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                try:
                    o = json.loads(line)
                except Exception:
                    continue
                g = (o.get("sentence_good") or "").strip()
                b = (o.get("sentence_bad") or "").strip()
                if g and b:
                    phen = o.get("phenomenon") or name
                    pairs.append({"phen": phen, "good": g, "bad": b})
    return pairs


def load_climp():
    pairs = []
    for f in sorted(glob.glob(f"{W}/eval/climp/*.csv")):
        name = os.path.basename(f)[:-4].replace("_1000", "")
        lines = []
        with open(f, encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                s = line.strip().strip('"').strip()
                if s:
                    lines.append(s)
        for i in range(0, len(lines) - 1, 2):
            pairs.append({"phen": name, "good": lines[i], "bad": lines[i + 1]})
    return pairs


def score_sentence(llm, text):
    """返回 sum(logprob)/n_tokens。越高越自然。"""
    try:
        r = llm(text, max_tokens=1, echo=True, logprobs=1,
                temperature=0.0, stop=[])
        lps = r["choices"][0]["logprobs"]["token_logprobs"]
        vals = [x for x in lps if x is not None]
        if not vals:
            return None
        return sum(vals) / len(vals)
    except Exception:
        return None


def eval_gguf(model_path, name, pairs, limit=None, tag=""):
    from llama_cpp import Llama

    if limit:
        pairs = pairs[:limit]

    t0 = time.time()
    llm = Llama(model_path=model_path, n_ctx=128, n_threads=32, verbose=False)
    print(f"  [load] {time.time()-t0:.1f}s  {len(pairs)} 对", flush=True)

    correct = 0
    skipped = 0
    detail = []
    t1 = time.time()

    for i, p in enumerate(pairs):
        sg = score_sentence(llm, p["good"])
        sb = score_sentence(llm, p["bad"])
        if sg is None or sb is None:
            skipped += 1
            continue
        ok = sg > sb
        if ok:
            correct += 1
        detail.append({"phen": p["phen"], "good": p["good"], "bad": p["bad"],
                       "sg": round(sg, 4), "sb": round(sb, 4), "ok": ok})

        if (i + 1) % 500 == 0:
            el = time.time() - t1
            done = i + 1
            eta = el / done * (len(pairs) - done)
            print(f"    {done}/{len(pairs)}  准确率 {correct/max(done-skipped,1)*100:.1f}%  "
                  f"ETA {eta:.0f}s", flush=True)

    n = len(detail)
    acc = correct / max(n, 1) * 100
    el = time.time() - t1
    print(f"  [done] {correct}/{n} = {acc:.1f}%   跳过 {skipped}   用时 {el:.0f}s")

    # 按现象分组
    by_phen = {}
    for d in detail:
        ph = d["phen"]
        by_phen.setdefault(ph, [0, 0])
        by_phen[ph][1] += 1
        if d["ok"]:
            by_phen[ph][0] += 1

    return {"model": name, "total": n, "correct": correct, "acc": round(acc, 2),
            "by_phen": {k: {"correct": v[0], "total": v[1],
                            "acc": round(v[0] / v[1] * 100, 1)}
                        for k, v in sorted(by_phen.items())},
            "elapsed_sec": round(el)}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="0=全量")
    ap.add_argument("--model", default="", help="只测指定模型")
    a = ap.parse_args()

    zb = load_zhoblimp()
    cl = load_climp()
    print(f"ZhoBLiMP {len(zb)} 对   CLiMP {len(cl)} 对")

    lim = a.limit if a.limit > 0 else None

    models = [
        ("Tiny-ZH-f16", f"{W}/out/tiny-zh-33m-sft-f16.gguf"),
        ("Tiny-ZH-Q4", f"{W}/out/tiny-zh-33m-sft-Q4_K_M.gguf"),
    ]
    if a.model:
        models = [(n, p) for n, p in models if a.model in n]

    results = []
    for tag, path in models:
        if not os.path.exists(path):
            print(f"[SKIP] {tag}: 文件不存在")
            continue
        print(f"\n{'='*74}\n{tag}\n{'='*74}")
        for setname, pairs in (("ZhoBLiMP", zb), ("CLiMP", cl)):
            print(f"\n  ▸ {setname}")
            r = eval_gguf(path, f"{tag}/{setname}", pairs, limit=lim)
            results.append(r)
            print(f"    按现象：")
            for ph, v in list(r["by_phen"].items())[:15]:
                print(f"      {ph:<38} {v['acc']:>5.1f}%  ({v['correct']}/{v['total']})")

    print(f"\n{'='*74}\n汇总\n{'='*74}")
    print(f"{'模型 / 评测集':<32}{'准确率':>10}{'对/总':>14}{'用时':>8}")
    for r in results:
        print(f"{r['model']:<32}{r['acc']:>9.1f}%{r['correct']:>7}/{r['total']:<6}{r['elapsed_sec']:>7}s")

    out = f"{W}/logs/blimp_results{'_lim' if lim else ''}.json"
    json.dump(results, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\n[json] {out}")


if __name__ == "__main__":
    main()
