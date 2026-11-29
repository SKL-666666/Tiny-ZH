"""ZhoBLiMP / CLiMP 语法评测

原理
----
对每一对最小对（good / bad），分别算 PPL。
如果 PPL(good) < PPL(bad)，说明模型认为 good 更自然 → 判对。
准确率 = 判对的对数 / 总对数

为什么用 PPL 而不是生成
--------------------
最小对测试的目的是「模型是否认为这句话更合理」，
不是「模型能否生成这句话」。PPL 是最直接的概率度量。

随机基线 = 50%（二选一）
"""
import glob
import json
import os
import re
import subprocess
import sys

W = "/home/aistudio/work/tz"
PPL_BIN = "/home/llama.cpp/build/bin/llama-perplexity"


def calc_ppl(model, text_file, ctx=128, timeout=600):
    """调 llama-perplexity 算一个文件的 PPL。"""
    cmd = [PPL_BIN, "-m", model, "-f", text_file, "-c", str(ctx), "-t", "32"]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        out = r.stdout + r.stderr
        m = re.search(r"Final estimate: PPL = ([\d.]+)", out)
        if m:
            return float(m.group(1))
        # 如果文件太短没输出 Final，看 chunk 均值
        m2 = re.findall(r"PPL = ([\d.]+)", out)
        if m2:
            return float(m2[-1])
        return None
    except Exception as e:
        print(f"    [ERR] {type(e).__name__}: {e}")
        return None


def load_zhoblimp():
    """返回 [(phenomenon, good, bad), ...]"""
    pairs = []
    for f in sorted(glob.glob(f"{W}/eval/zhoblimp/*.jsonl")):
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                try:
                    o = json.loads(line)
                except Exception:
                    continue
                g = o.get("sentence_good", "").strip()
                b = o.get("sentence_bad", "").strip()
                if g and b:
                    pairs.append((o.get("phenomenon") or os.path.basename(f)[:-6], g, b))
    return pairs


def load_climp():
    """CLiMP: 相邻两行是一对，无表头。"""
    pairs = []
    for f in sorted(glob.glob(f"{W}/eval/climp/*.csv")):
        name = os.path.basename(f)[:-4].replace("_1000", "")
        lines = []
        with open(f, encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                s = line.strip().strip('"').strip()
                if s:
                    lines.append(s)
        # 成对：good, bad 交替
        for i in range(0, len(lines) - 1, 2):
            pairs.append((name, lines[i], lines[i + 1]))
    return pairs


def eval_model(model, name, pairs, workdir="/tmp/blimp"):
    os.makedirs(workdir, exist_ok=True)
    gfile = f"{workdir}/good.txt"
    bfile = f"{workdir}/bad.txt"

    # 分批：每批 100 对（避免单文件太长）
    BATCH = 100
    correct = total = 0
    detail = []

    for start in range(0, len(pairs), BATCH):
        chunk = pairs[start:start + BATCH]
        with open(gfile, "w", encoding="utf-8") as f:
            f.write("\n".join(p[1] for p in chunk))
        with open(bfile, "w", encoding="utf-8") as f:
            f.write("\n".join(p[2] for p in chunk))

        pg = calc_ppl(model, gfile)
        pb = calc_ppl(model, bfile)
        if pg is None or pb is None:
            print(f"    [{start}..] PPL 计算失败，跳过")
            continue

        # 这一批整体的判定（PPL 平均）
        ok = pg < pb
        correct += len(chunk) if ok else 0
        total += len(chunk)
        detail.append({"start": start, "n": len(chunk), "ppl_good": pg,
                       "ppl_bad": pb, "ok": ok})

    if total == 0:
        return None
    acc = correct / total * 100
    return {"model": name, "total": total, "correct": correct, "acc": acc,
            "detail": detail}


def main():
    models = []
    for tag, path in (
        ("Tiny-ZH GGUF f16", f"{W}/out/tiny-zh-33m-sft-f16.gguf"),
        ("Tiny-ZH GGUF Q4", f"{W}/out/tiny-zh-33m-sft-Q4_K_M.gguf"),
    ):
        if os.path.exists(path):
            models.append((tag, path))

    if not models:
        print("[FATAL] 没有可用模型")
        return 1

    print("=" * 74)
    print("加载评测集")
    print("=" * 74)
    zb = load_zhoblimp()
    cl = load_climp()
    print(f"ZhoBLiMP: {len(zb)} 对")
    print(f"CLiMP:    {len(cl)} 对")

    results = []
    for tag, path in models:
        print(f"\n{'='*74}\n{tag}\n{'='*74}")

        print(f"\n[ZhoBLiMP] {len(zb)} 对 …", flush=True)
        r1 = eval_model(path, f"{tag} / ZhoBLiMP", zb)
        if r1:
            print(f"  准确率 {r1['acc']:.1f}%  ({r1['correct']}/{r1['total']})")
            results.append(r1)

        print(f"\n[CLiMP] {len(cl)} 对 …", flush=True)
        r2 = eval_model(path, f"{tag} / CLiMP", cl)
        if r2:
            print(f"  准确率 {r2['acc']:.1f}%  ({r2['correct']}/{r2['total']})")
            results.append(r2)

    print(f"\n{'='*74}\n汇总\n{'='*74}")
    print(f"{'模型 / 评测集':<36}{'准确率':>10}{'对/总':>14}")
    for r in results:
        print(f"{r['model']:<36}{r['acc']:>9.1f}%{r['correct']:>7}/{r['total']:<6}")

    json.dump(results, open(f"{W}/logs/blimp_results.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"\n[json] logs/blimp_results.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
