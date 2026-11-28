"""
21 题严格测试（105 分制）+ 复读抑制

复读抑制三件套
-------------
1. repetition_penalty  对最近 N 个 token 降权
2. no_repeat_ngram     禁止出现已生成的 4-gram
3. top_p + temperature 采样而非贪心

历史基准
  Tiny-ZH-31.5M    8/105  (7.6%)
  Tiny-ZH-64M-v1  19/105 (18.1%)
  Tiny-ZH-64M-v2  42/105 (40.0%)
  minimind-3      74/105 (70.5%)
"""
import re
import sys

import torch
from tokenizers import Tokenizer

sys.path.insert(0, "/home/aistudio/work/tz/code")
from config import ModelConfig, EOS_ID
from model import TinyZH

# ---------------- 题库（三档 6/8/7）----------------
EASY = [
    ("你好", ["你好", "我", "帮"]),
    ("你是谁？", ["我", "模型", "助手", "zh", "Tiny"]),
    ("你叫什么名字？", ["叫", "名字", "我"]),
    ("你能做什么？", ["可以", "帮", "回答", "问题"]),
    ("早上好", ["早上", "好", "你"]),
    ("今天天气怎么样？", ["天气", "今天", "好"]),
]
MEDIUM = [
    ("什么是人工智能？", ["人工智能", "机器", "智能", "计算机"]),
    ("推荐几本好看的中文小说。", ["小说", "推荐", "中国", "红"]),
    ("我今天心情不太好，怎么办？", ["心情", "可以", "建议", "休息"]),
    ("为什么天空是蓝色的？", ["蓝", "光", "散射", "天空"]),
    ("怎么样才能学好一门语言？", ["语言", "练习", "多", "学"]),
    ("北京有哪些值得去的地方？", ["北京", "故宫", "长城", "可以"]),
    ("怎么才能早起？", ["早起", "睡", "时间", "习惯"]),
    ("如何做一道番茄炒蛋？", ["番茄", "蛋", "炒", "放"]),
]
HARD = [
    ("给我讲个短一点的故事。", ["故事", "有", "一个", "他"]),
    ("帮我写一句描写春天的话。", ["春", "花", "绿", "草"]),
    ("解释一下什么是互联网。", ["互联网", "网络", "连接", "信息"]),
    ("为什么人会做梦？", ["梦", "睡", "大脑", "记忆"]),
    ("什么是幸福？", ["幸福", "快乐", "生活", "满足"]),
    ("怎么看待失败？", ["失败", "成功", "经验", "可以"]),
    ("描述一下你理想中的一天。", ["一天", "早上", "希望", "我"]),
]
TIERS = [("简单", EASY, 30), ("中等", MEDIUM, 40), ("困难", HARD, 35)]


def clean(s):
    for t in ("<|im_end|>", "<|im_start|>", "<|pad|>"):
        s = s.replace(t, "")
    return s.strip()


def rep4(s):
    if len(s) < 5:
        return 0.0
    g = [s[i:i + 4] for i in range(len(s) - 3)]
    return 1 - len(set(g)) / len(g) if g else 0.0


def garbled(s):
    if not s:
        return 1.0
    bad = sum(1 for c in s if c == "\ufffd" or (ord(c) < 32 and c not in "\n\t"))
    return bad / len(s)


def score(text, kws):
    s = clean(text)
    d = {}
    d["no_garbled"] = int(garbled(s) < 0.01 and len(s) > 0)
    d["length_ok"] = int(8 <= len(s) <= 400)
    r = rep4(s)
    d["no_repeat"] = int(r <= 0.20)
    d["relevant"] = int(sum(1 for k in kws if k in s) >= 1)
    d["ends_punct"] = int(bool(s) and s[-1] in "。！？…!?.")
    d["score"] = sum(d.values())
    d["_rep"] = round(r, 3)
    d["len"] = len(s)
    return d, s


@torch.no_grad()
def gen(model, tok, prompt, n=100, temp=0.75, top_p=0.9,
        rep_pen=1.25, no_rep_ngram=4):
    """带复读抑制的生成。"""
    ids = tok.encode(prompt).ids
    seq = torch.tensor([ids], dtype=torch.long, device="cuda")
    out = []
    for _ in range(n):
        logits = model(seq)["logits"][0, -1].float() / temp

        # 1. repetition penalty
        if rep_pen > 1 and out:
            for tid in set(out[-32:]):
                if logits[tid] > 0:
                    logits[tid] /= rep_pen
                else:
                    logits[tid] *= rep_pen

        # 2. no_repeat_ngram（禁止 4-gram 重复）
        if no_rep_ngram > 1 and len(out) >= no_rep_ngram:
            prefix = tuple(out[-(no_rep_ngram - 1):])
            banned = set()
            for i in range(len(out) - no_rep_ngram + 1):
                ng = tuple(out[i:i + no_rep_ngram])
                if ng[:-1] == prefix:
                    banned.add(ng[-1])
            for tid in banned:
                logits[tid] = -float("inf")

        # 3. top_p 采样
        sp, si = torch.topk(torch.softmax(logits, -1), 40)
        cum = torch.cumsum(sp, -1)
        keep = cum <= top_p
        keep[0] = True
        sp, si = sp[keep], si[keep]
        nxt = int(si[torch.multinomial(sp / sp.sum(), 1)])

        if nxt == EOS_ID:
            break
        out.append(nxt)
        seq = torch.cat([seq, torch.tensor([[nxt]], dtype=torch.long, device="cuda")], dim=1)
        if seq.shape[1] > 1000:
            seq = seq[:, -1000:]
    return tok.decode(out)


def main():
    tok = Tokenizer.from_file("/home/aistudio/work/tz/tokenizer/tokenizer.json")
    ck = torch.load("/home/aistudio/work/tz/out/pretrain/best.pt", map_location="cpu")
    cfg = ModelConfig()
    model = TinyZH(cfg).cuda()
    model.load_state_dict(ck)
    model.eval()
    print("=" * 74)
    print(f"25x 模型  best_val 3.5419  PPL 34.5  params {sum(p.numel() for p in model.parameters()):,}")
    print("复读抑制: rep_penalty=1.25, no_repeat_ngram=4, temp=0.75, top_p=0.9")
    print("=" * 74)

    total = 0
    tsum = {}
    all_out = []

    for tier, qs, pts in TIERS:
        s_sum = 0
        print(f"\n{'─'*74}\n【{tier}】{len(qs)} 题 × 5 = {len(qs)*5} 分\n")
        for q, kws in qs:
            body = gen(model, tok, f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n", 100)
            d, s = score(body, kws)
            s_sum += d["score"]
            total += d["score"]
            all_out.append({"tier": tier, "q": q, "out": s, "score": d["score"], "rep": d["_rep"]})
            print(f"  ▸ {q}")
            print(f"    {s[:130]}")
            print(f"    [{d['score']}/5  长度{d['len']}  复读{d['_rep']}]")
        tsum[tier] = s_sum
        print(f"  小计 {s_sum}/{len(qs)*5}")

    print("\n" + "=" * 74)
    print("最终得分")
    print("=" * 74)
    for tier, qs, pts in TIERS:
        print(f"  {tier:<4} {tsum[tier]:>3}/{pts}")
    print(f"  {'合计':<4} {total:>3}/105  ({total/105*100:.1f}%)")
    print()
    print("历史对照：")
    for n, v in (("Tiny-ZH-31.5M", 8), ("64M-v1 ShareGPT", 19),
                 ("64M-v2 minimind", 42), ("minimind-3 原版", 74)):
        print(f"  {n:<22}{v:>3}/105 ({v/105*100:>4.1f}%)")
    print(f"  {'本次 33.37M 25x':<20}{total:>3}/105 ({total/105*100:>4.1f}%)")
    print("=" * 74)

    import json
    with open("/home/aistudio/work/tz/logs/eval_25x.json", "w", encoding="utf-8") as f:
        json.dump({"total": total, "tiers": tsum, "detail": all_out}, f,
                  ensure_ascii=False, indent=2)
    print(f"\n[json] logs/eval_25x.json")
    return total


if __name__ == "__main__":
    main()
