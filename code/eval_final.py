"""21 题 × 5 = 105 分，用最新方案（纯中文屏蔽 + 分级 ngram）

与之前所有版本的区别
------------------
1. 物理屏蔽 1757 个非中文 token（英文永不可能出现）
2. 分级 no_repeat_ngram（5→4→3 动态）
3. temp=0.8 采样（贪心必然复读）

评分标准（严格版，修正之前的漏洞）
  1. 纯中文（无英文字母）                   1分
  2. 长度 15-400 字（太短/太长都扣）        1分
  3. 4-gram 复读率 <= 0.15                  1分
  4. 语义相关（关键词命中 >= 1 个）         1分
  5. 有句末标点或自然收尾                  1分
"""
import json
import sys

import torch
from tokenizers import Tokenizer

sys.path.insert(0, "/home/aistudio/work/tz/code")
from config import ModelConfig, EOS_ID
from model import TinyZH

EASY = [
    ("你好", ["你好", "我", "帮", "什么"]),
    ("你是谁？", ["我", "模型", "助手", "小"]),
    ("你叫什么名字？", ["叫", "名字"]),
    ("你能做什么？", ["可以", "帮", "回答", "问题"]),
    ("早上好", ["早上", "好"]),
    ("今天天气怎么样？", ["天气", "今天", "好"]),
]
MEDIUM = [
    ("什么是人工智能？", ["人工智能", "机器", "智能", "计算机"]),
    ("推荐几本好看的中文小说。", ["小说", "推荐", "书"]),
    ("我今天心情不太好，怎么办？", ["心情", "可以", "建议", "休息"]),
    ("为什么天空是蓝色的？", ["蓝", "光", "天空"]),
    ("怎么样才能学好一门语言？", ["语言", "练习", "学"]),
    ("北京有哪些值得去的地方？", ["北京", "故宫", "长城"]),
    ("怎么才能早起？", ["早起", "睡", "时间"]),
    ("如何做一道番茄炒蛋？", ["番茄", "蛋", "炒"]),
]
HARD = [
    ("给我讲个短一点的故事。", ["故事", "有", "他"]),
    ("帮我写一句描写春天的话。", ["春", "花", "绿"]),
    ("解释一下什么是互联网。", ["互联网", "网络", "信息"]),
    ("为什么人会做梦？", ["梦", "睡"]),
    ("什么是幸福？", ["幸福", "快乐", "生活"]),
    ("怎么看待失败？", ["失败", "成功", "经验"]),
    ("描述一下你理想中的一天。", ["一天", "早上", "我"]),
]
TIERS = [("简单", EASY, 30), ("中等", MEDIUM, 40), ("困难", HARD, 35)]


def build_zh_mask(tok):
    V = tok.get_vocab_size()
    allow = []
    for i in range(V):
        s = tok.decode([i])
        if "\ufffd" in s or not s:
            continue
        if any("\u4e00" <= c <= "\u9fff" for c in s):
            allow.append(i)
        elif any(c.isascii() and c.isalpha() for c in s):
            continue
        elif all(not c.isalnum() for c in s):
            allow.append(i)
    return allow


def rep4(s):
    if len(s) < 5:
        return 0.0
    g = [s[i:i + 4] for i in range(len(s) - 3)]
    return 1 - len(set(g)) / len(g) if g else 0.0


def score(s, kws):
    d = {}
    has_en = any(c.isascii() and c.isalpha() for c in s)
    d["纯中文"] = int(not has_en)
    d["长度合适"] = int(15 <= len(s) <= 400)
    r = rep4(s)
    d["不复读"] = int(r <= 0.15)
    hit = [k for k in kws if k in s]
    d["语义相关"] = int(len(hit) >= 1)
    d["正常收尾"] = int(bool(s) and s[-1] in "。！？…")
    d["score"] = sum(v for k, v in d.items() if k != "score")
    d["单分"] = {k: v for k, v in d.items() if k not in ("score", "单分")}
    d["_rep"] = round(r, 3)
    d["_hit"] = hit
    return d


@torch.no_grad()
def gen(model, tok, mask, prompt, n=100, temp=0.8, top_p=0.9, ng=5):
    ids = tok.encode(prompt).ids
    seq = torch.tensor([ids], dtype=torch.long, device="cuda")
    out = []
    for _ in range(n):
        logits = model(seq)["logits"][0, -1].float() / temp
        logits = logits + mask

        cur_ng = ng
        if len(out) > 40:
            tail = out[-30:]
            for k in (5, 4, 3):
                grams = [tuple(tail[i:i + k]) for i in range(len(tail) - k + 1)]
                if grams and len(set(grams)) / len(grams) < 0.7:
                    cur_ng = k
                    break
        if cur_ng > 1 and len(out) >= cur_ng:
            prefix = tuple(out[-(cur_ng - 1):])
            banned = set()
            for i in range(len(out) - cur_ng + 1):
                g = tuple(out[i:i + cur_ng])
                if g[:-1] == prefix:
                    banned.add(g[-1])
            for tid in banned:
                logits[tid] = -float("inf")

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
    return tok.decode(out).replace("<|im_end|>", "").replace("<|im_start|>", "").strip()


def main():
    tok = Tokenizer.from_file("/home/aistudio/work/tz/tokenizer/tokenizer.json")
    ck = torch.load("/home/aistudio/work/tz/out/pretrain/best.pt", map_location="cpu")
    cfg = ModelConfig()
    model = TinyZH(cfg).cuda()
    model.load_state_dict(ck)
    model.eval()

    allow = build_zh_mask(tok)
    V = tok.get_vocab_size()
    mask = torch.full((V,), float("-inf"), device="cuda")
    mask[torch.tensor(allow, device="cuda")] = 0.0
    mask[EOS_ID] = 0.0

    print("=" * 78)
    print(f"Tiny-ZH 33.37M  25x  best_val 3.5419")
    print(f"解码方案: 纯中文屏蔽({len(allow)}/{V}) + temp0.8 + 分级ngram")
    print("=" * 78)

    total = 0
    tsum = {}
    details = []

    for tier, qs, pts in TIERS:
        s_sum = 0
        print(f"\n{'─'*78}\n【{tier}】{len(qs)}题 × 5 = {len(qs)*5}分\n")
        for q, kws in qs:
            out = gen(model, tok, mask,
                      f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n")
            d = score(out, kws)
            s_sum += d["score"]
            total += d["score"]
            details.append({"tier": tier, "q": q, "out": out, **d})
            print(f"▸ {q}")
            print(f"  {out[:150]}")
            checks = d["单分"]
            marks = " ".join(f"{'✓' if v else '✗'}{k}" for k, v in checks.items())
            print(f"  [{d['score']}/5] {marks} 复读{d['_rep']} 命中{d['_hit']}")
            print()
        tsum[tier] = s_sum
        print(f"  小计 {s_sum}/{len(qs)*5}")

    print("\n" + "=" * 78)
    print("最终得分")
    print("=" * 78)
    for tier, qs, pts in TIERS:
        print(f"  {tier:<4} {tsum[tier]:>3}/{pts}")
    print(f"  {'合计':<4} {total:>3}/105  ({total/105*100:.1f}%)")
    print()
    print("历史对照：")
    for n, v in (("Tiny-ZH-31.5M", 8), ("64M-v1 ShareGPT", 19),
                 ("64M-v2 minimind", 42), ("minimind-3 原版", 74)):
        print(f"  {n:<22}{v:>3}/105 ({v/105*100:>4.1f}%)")
    print(f"  {'v2-33.37M 25x（本次）':<18}{total:>3}/105 ({total/105*100:>4.1f}%)")
    print("=" * 78)

    with open("/home/aistudio/work/tz/logs/eval_final.json", "w", encoding="utf-8") as f:
        json.dump({"total": total, "tiers": tsum, "detail": details}, f,
                  ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
