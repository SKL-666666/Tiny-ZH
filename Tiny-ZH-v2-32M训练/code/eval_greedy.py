"""21 题 × 5 = 105 分，纯贪心解码，无任何复读抑制

与之前版本的区别
---------------
- temp=0（贪心，argmax）
- 无 repetition_penalty
- 无 no_repeat_ngram
- 无 top_p 采样

这是最诚实的测法：模型想输出什么就输出什么。
"""
import json
import sys

import torch
from tokenizers import Tokenizer

sys.path.insert(0, "/home/aistudio/work/tz/code")
from config import ModelConfig, EOS_ID
from model import TinyZH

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


@torch.no_grad()
def gen(model, tok, prompt, n=100):
    ids = tok.encode(prompt).ids
    seq = torch.tensor([ids], dtype=torch.long, device="cuda")
    out = []
    for _ in range(n):
        logits = model(seq)["logits"][0, -1].float()
        nxt = int(logits.argmax())          # 纯贪心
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
    print("=" * 76)
    print(f"25x base model  纯贪心解码  无任何复读抑制")
    print(f"best_val 3.5419  PPL 34.5  params {sum(p.numel() for p in model.parameters()):,}")
    print("=" * 76)

    results = []
    for tier, qs, pts in TIERS:
        print(f"\n{'─'*76}\n【{tier}】{len(qs)} 题\n")
        for q, kws in qs:
            body = gen(model, tok, f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n", 100)
            s = clean(body)
            r = rep4(s)
            hit = [k for k in kws if k in s]
            results.append({"tier": tier, "q": q, "out": s, "rep": round(r, 3),
                            "len": len(s), "hit": hit})
            print(f"▸ {q}")
            print(f"  {s}")
            print(f"  [长度{len(s)}  复读{r:.2f}  命中{hit}]")
            print()

    with open("/home/aistudio/work/tz/logs/eval_greedy.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("=" * 76)
    reps = [r["rep"] for r in results]
    print(f"平均复读率 {sum(reps)/len(reps):.3f}")
    print(f"复读<0.2 的题数 {sum(1 for x in reps if x<0.2)}/{len(reps)}")
    print(f"[json] logs/eval_greedy.json")
    print("=" * 76)


if __name__ == "__main__":
    main()
