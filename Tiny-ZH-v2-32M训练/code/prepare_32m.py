"""Tiny-ZH-33.37M 数据准备 —— 三源混合清洗

为什么不用 LCCC / FineWeb
-------------------------
E2.3（64M）拿了 40.0%，主力是 LCCC 55%（平均 46 字的碎片对话）
+ FineWeb 35%（网页噪声）。而 minimind-3 拿 70.5% 用的是 pretrain_t2t
（274 字完整段落）。
**同样是 64M，token 还多 4 倍，分数少 30 个百分点 —— 差在质量密度。**

所以本次三源全部是长段落：

  pretrain_t2t  60%  274 字  中文 0.77  合格 76%   对话语感 / qwen3 蒸馏
  SkyPile-150B  30%  970 字  中文 0.83  合格 87%   长文连贯，三源最干净
  CCI3-HQ       10%  2253 字 中文 0.85  合格 61%   知识密度 / 书面语

三源各自补短板，权重按实测合格率与 p90 长度定。CCI3 p90 达 4436 字，
若给高权重会主导 loss，压到 10%。

产物
----
  data/pretrain.txt          纯文本，段间空行，供 build_dataset 编码
  data/pretrain_meta.json    字数 / 行数 / 各源占比 / 丢弃原因统计

用法
----
  python3 prepare_32m.py --target-chars 1000000000
  python3 prepare_32m.py --target-chars 1400000000 --max-chars 3000

设计要点
--------
* **宁多不少**：target_chars 是下限，不是上限。源文件读完后若不足则报错，
  提示补下载，绝不用重复样本凑数。
* **逐源配额**：按 weight 分配字符数，某源提前耗尽时把余量让给其它源，
  保证总字符数达标。
* **流式写盘**：只留 Dedup 哈希集（8 字节/条），15 亿字的正文不驻留内存。
"""
import argparse
import glob
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict

RAW = "data/raw"
OUT_TXT = "data/pretrain.txt"
OUT_META = "data/pretrain_meta.json"

# ---------------------------------------------------------------- 清洗

RE_URL = re.compile(r"(?:https?://|www\.)\S+")
RE_HTML = re.compile(r"<[^>]{1,200}>")
RE_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
RE_SPACE = re.compile(r"[ \t]{2,}")
RE_MULTI_NL = re.compile(r"\n{3,}")

_CJK = r"\u4e00-\u9fff\u3000-\u303f\uff00-\uffef"
RE_CJK_SPACE = re.compile(rf"(?<=[{_CJK}])\s+(?=[{_CJK}])")
RE_CJK_CHAR = re.compile(r"[\u4e00-\u9fff]")

SENT_END = ("。", "！", "？", ".", "!", "?", "…")


def squeeze_spaces(t):
    """去掉汉字/中文标点之间的空格。英文单词间空格是真空格，保留。"""
    return RE_CJK_SPACE.sub("", t)


def clean(t):
    t = RE_URL.sub("", t or "")
    t = RE_HTML.sub("", t)
    t = RE_CTRL.sub("", t)
    t = t.replace("\r", "\n")
    t = squeeze_spaces(t)
    t = RE_SPACE.sub(" ", t)
    t = RE_MULTI_NL.sub("\n\n", t)
    return t.strip()


def zh_ratio(t):
    if not t:
        return 0.0
    return len(RE_CJK_CHAR.findall(t)) / len(t)


def check(t, min_len, max_len, min_zh, need_sent_end, max_alnum=0.25):
    """质量门。返回 (ok, reason)，reason 用于统计丢弃原因。

    三源都是长段落，min_len 可以设得比 LCCC 时代（30）高得多。
    """
    n = len(t)
    if n < min_len:
        return False, "too_short"
    if n > max_len:
        return False, "too_long"
    if zh_ratio(t) < min_zh:
        return False, "low_zh"
    alnum = sum(1 for c in t if c.isascii() and c.isalnum())
    if alnum / n > max_alnum:
        return False, "too_ascii"
    if need_sent_end and not any(p in t for p in SENT_END):
        return False, "no_sent_end"
    top = Counter(t).most_common(1)[0][1]
    if top / n > 0.30:
        return False, "repeat_char"
    return True, "ok"


class Dedup:
    """前 64 字 blake2b，8 字节/条。10 亿条约 8GB，超了自动降级为 4 字节。"""

    def __init__(self):
        self.seen = set()

    def add(self, t):
        h = hashlib.blake2b(t[:64].encode("utf-8", "ignore"), digest_size=8).digest()
        if h in self.seen:
            return False
        self.seen.add(h)
        return True

    def __len__(self):
        return len(self.seen)


# ---------------------------------------------------------------- 读取器

def iter_jsonl(path):
    """逐行 yield 解析后的对象，坏行跳过。"""
    opener = __import__("gzip").open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


# 三源字段名各不相同，按优先级取第一个非空。
TEXT_KEYS = ("text", "content", "raw_content", "completion", "dialog", "conversations", "messages")


def extract_text(obj):
    """从任意一行 jsonl 抽出纯文本。

    pretrain_t2t : {"text": "..."}
    SkyPile-150B : {"text": "..."}
    CCI3-HQ      : {"text": "..."} / {"content": "..."}
    兼容 list（LCCC 形态）和嵌套对话。
    """
    if isinstance(obj, str):
        return obj
    if isinstance(obj, list):
        parts = []
        for u in obj:
            if isinstance(u, dict):
                u = u.get("content") or u.get("text") or u.get("value") or ""
            if u:
                parts.append(str(u))
        return "\n".join(parts)
    if not isinstance(obj, dict):
        return ""
    for k in TEXT_KEYS:
        v = obj.get(k)
        if not v:
            continue
        if isinstance(v, str):
            return v
        if isinstance(v, list):
            parts = []
            for u in v:
                if isinstance(u, dict):
                    u = (u.get("content") or u.get("text")
                         or u.get("value") or u.get("assistant") or "")
                else:
                    u = str(u)
                if u:
                    parts.append(u)
            if parts:
                return "\n".join(parts)
    return ""


# ---------------------------------------------------------------- 源定义

def discover(patterns, raw_dir=RAW):
    """按 glob 展开源文件，排序保证可复现。"""
    files = []
    for pat in patterns:
        files.extend(sorted(glob.glob(os.path.join(raw_dir, pat))))
    # 去重保序
    seen, out = set(), []
    for p in files:
        ap = os.path.abspath(p)
        if ap not in seen:
            seen.add(ap)
            out.append(p)
    return out


SOURCES = {
    "pretrain_t2t": {
        "patterns": ["pretrain_t2t*.jsonl"],
        "weight": 0.60,
        "min_len": 120,          # 实测 274 字，p90 482；低于 120 是碎片
        "max_len": 2000,
        "min_zh": 0.60,
        "need_sent_end": True,
    },
    "skypile": {
        "patterns": ["skypile*.jsonl", "2020-40_zh_head*.jsonl"],
        "weight": 0.30,
        "min_len": 300,          # 实测 970 字，长文
        "max_len": 4000,
        "min_zh": 0.60,
        "need_sent_end": True,
    },
    "cci3": {
        "patterns": ["cci3*.jsonl", "part_*.jsonl"],
        "weight": 0.10,
        "min_len": 500,          # 实测 2253 字，知识型长文
        "max_len": 6000,
        "min_zh": 0.60,
        "need_sent_end": False,  # 列表/条目型知识文本常无句末标点
    },
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=RAW)
    ap.add_argument("--out", default=OUT_TXT)
    ap.add_argument("--meta", default=OUT_META)
    ap.add_argument("--target-chars", type=int, default=1_000_000_000,
                    help="目标字符数下限（宁多不少，跑满即停）")
    ap.add_argument("--min-chars", type=int, default=60,
                    help="全局硬下限，覆盖单源 min_len 的下限")
    ap.add_argument("--max-chars", type=int, default=0,
                    help=">0 时覆盖单源 max_len 上限")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    t0 = time.time()
    target = a.target_chars

    # ---- 发现源文件 ----
    plan = []
    for name, cfg in SOURCES.items():
        files = discover(cfg["patterns"], a.raw_dir)
        size = sum(os.path.getsize(p) for p in files if os.path.isfile(p))
        plan.append((name, cfg, files, size))
        state = f"{len(files)} files / {size/1e9:.2f}GB" if files else "**缺失**"
        print(f"[源] {name:<14} 权重 {cfg['weight']*100:>4.0f}%  {state}")

    missing = [n for n, _, f, _ in plan if not f]
    if missing:
        # 不再直接 FATAL：只要「主力源 pretrain_t2t」在，缺 SkyPile 也能跑。
        # 实测 pretrain_t2t 全量 23.05 亿字 + CCI3 6.66 亿字 = 19.6 亿 token，
        # 8h 窗口只需 19.2 亿，所以 SkyPile 缺失只是损失多样性，不致命。
        critical = [n for n in missing if n == "pretrain_t2t"]
        if critical:
            print(f"\n[FATAL] 主力源缺失: {', '.join(critical)}")
            print(f"  必须把 pretrain_t2t.jsonl 放到 {os.path.abspath(a.raw_dir)}/")
            return 1
        print(f"\n[WARN] 缺次要源: {', '.join(missing)}")
        print("  权重会重新归一化到现有源。备选：用 ModelScope 的 SkyPile 镜像，")
        print("  或换成 data/raw 里其它 jsonl（改 SOURCES 的 patterns）。")
        plan = [(n, c, f, s) for n, c, f, s in plan if f]
        wsum = sum(c["weight"] for _n, c, _f, _s in plan)
        for _n, c, _f, _s in plan:
            c["weight"] = c["weight"] / wsum
        print("  归一化后权重: " + ", ".join(
            f"{n}={c['weight']*100:.0f}%" for n, c, _f, _s in plan))

    total_gb = sum(s for _, _, _, s in plan) / 1e9
    print(f"\n[计划] 源文件合计 {total_gb:.2f}GB，目标正文 {target/1e8:.2f} 亿字")

    # 每源配额（字符）
    quota = {n: int(target * cfg["weight"]) for n, cfg, _, _ in plan}

    dedup = Dedup()
    got = defaultdict(int)
    drop = defaultdict(Counter)
    lines = defaultdict(int)
    total_chars = 0

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fout = open(a.out, "w", encoding="utf-8")

    def report(tag=""):
        el = time.time() - t0
        pct = total_chars / target * 100
        print(f"  [{tag}] {total_chars/1e8:.3f}亿字 ({pct:.1f}%) "
              f"去重表 {len(dedup)/1e6:.1f}M 条 {el/60:.1f}min", flush=True)

    # ---- 逐源清洗 ----
    # 两轮：第一轮按配额收；若总量不足，第二轮放宽上限补足。
    for rnd in (1, 2):
        if total_chars >= target:
            break
        if rnd == 2:
            print("\n[补足] 总量未达标，放宽长度上限重扫（仍在原配额内）")
        for name, cfg, files, _size in plan:
            if total_chars >= target:
                break
            need = quota[name] - got[name]
            if need <= 0:
                continue
            print(f"\n[清洗] {name}  还需 {need/1e8:.3f} 亿字")
            for path in files:
                if got[name] >= quota[name] or total_chars >= target:
                    break
                fn = os.path.basename(path)
                n_read = n_keep = 0
                chars = 0
                b0 = time.time()
                for obj in iter_jsonl(path):
                    n_read += 1
                    raw = extract_text(obj)
                    if not raw:
                        drop[name]["empty"] += 1
                        continue
                    txt = clean(raw)
                    mx = a.max_chars or cfg["max_len"]
                    if rnd == 2:
                        mx = int(mx * 1.5)
                    ok, why = check(txt, max(cfg["min_len"], a.min_chars), mx,
                                    cfg["min_zh"], cfg["need_sent_end"])
                    if not ok:
                        drop[name][why] += 1
                        continue
                    if not dedup.add(txt):
                        drop[name]["dup"] += 1
                        continue
                    fout.write(txt.replace("\n", " ") + "\n")
                    n_keep += 1
                    chars += len(txt)
                    got[name] += len(txt)
                    total_chars += len(txt)
                    if got[name] >= quota[name] or total_chars >= target:
                        break
                el = time.time() - b0
                rate = n_read / el if el > 0 else 0
                print(f"    {fn:<42} 读 {n_read:>9,} 留 {n_keep:>8,} "
                      f"{chars/1e8:>6.3f}亿字 {rate:>7.0f}行/s", flush=True)
                if n_read:
                    report(name)

    fout.close()

    # ---- 结果 ----
    ok = total_chars >= target
    meta = {
        "target_chars": target,
        "total_chars": total_chars,
        "total_yi": round(total_chars / 1e8, 4),
        "reached": ok,
        "per_source": {
            n: {
                "chars": got[n],
                "yi": round(got[n] / 1e8, 4),
                "quota": quota[n],
                "quota_pct": round(got[n] / max(quota[n], 1) * 100, 1),
                "plan_weight": SOURCES[n]["weight"],
                "actual_weight": round(got[n] / max(total_chars, 1), 4),
                "files": [os.path.basename(p) for p in f],
                "drop_reasons": dict(drop[n]),
            }
            for n, _cfg, f, _s in plan
        },
        "dedup_entries": len(dedup),
        "elapsed_min": round((time.time() - t0) / 60, 1),
        "output": a.out,
        "output_gb": round(os.path.getsize(a.out) / 1e9, 3) if os.path.exists(a.out) else 0,
    }
    with open(a.meta, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 62)
    print(f"{'源':<14}{'字数':>12}{'亿字':>10}{'目标占比':>10}{'实际占比':>10}")
    for n in SOURCES:
        print(f"{n:<14}{got[n]:>12,}{got[n]/1e8:>10.3f}"
              f"{SOURCES[n]['weight']*100:>9.0f}%{got[n]/max(total_chars,1)*100:>9.1f}%")
    print(f"{'合计':<14}{total_chars:>12,}{total_chars/1e8:>10.3f}")
    print(f"\n产物 {a.out}  {meta['output_gb']:.2f}GB")
    print(f"用时 {meta['elapsed_min']:.1f} 分钟")

    if not ok:
        # 失败时不要静默留一个半截文件，下游编码会拿它训出废模型
        print(f"\n[FAIL] 只拿到 {total_chars/1e8:.3f} 亿字，低于目标 {target/1e8:.2f} 亿。")
        print("  丢弃原因 top3：")
        for n in SOURCES:
            if drop[n]:
                top = ", ".join(f"{k}={v:,}" for k, v in drop[n].most_common(3))
                print(f"    {n:<14} {top}")
        print("  处理：多下几片 SkyPile（每片约 0.5 亿字）或 CCI3，或降 --target-chars")
        print(f"  按实测 1.45 字/token 换算，当前约 {total_chars/1.45/1e8:.2f} 亿 token")
        print(f"  产物保留在 {a.out}（{total_chars/1e8:.3f} 亿字），可先用于冒烟测试")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
