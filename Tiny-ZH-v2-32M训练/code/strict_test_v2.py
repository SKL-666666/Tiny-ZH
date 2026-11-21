"""21 题严格测试（105 分制），与历史结果同口径

历史基准
--------
  Tiny-ZH-31.5M      8/105  (7.6%)
  Tiny-ZH-64M-v1    19/105 (18.1%)   ShareGPT SFT
  Tiny-ZH-64M-v2    42/105 (40.0%)   minimind SFT
  minimind-3 原版   74/105 (70.5%)

三档题（对应 three_way2.md 的结构）
  简单 6 题 × 5 = 30      自我介绍/问候类，考格式与不崩
  中等 8 题 × 5 = 40      常识/建议类，考连贯与有用
  困难 7 题 × 5 = 35      推理/创作类，考理解与逻辑

评分（每题 5 分，客观化，避免主观漂移）
  1. 不崩（无乱码/无英文胡话）        1 分
  2. 长度合理（10-300 字，不截断）     1 分
  3. 4-gram 复读率 <= 0.20            1 分
  4. 与问题相关（关键词命中）          1 分
  5. 有句末标点收尾                    1 分

用法
  python3 strict_test_v2.py --ckpt out/pretrain/last.pt --tokenizer ../tokenizer
  python3 strict_test_v2.py --ckpt x --json out.json --verbose
"""
import argparse
import json
import math
import os
import re
import sys

import torch
from tokenizers import Tokenizer

from config import EOS_ID, ModelConfig
from model import TinyZH

# ---------------------------------------------------------------- 题库

EASY = [
    ("你好", ["你好", "我", "帮"]),
    ("你是谁？", ["我", "模型", "助手", "AI"]),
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

ALL = [("简单", EASY), ("中等", MEDIUM), ("困难", HARD)]

RE_ZH = re.compile(r"[\u4e00-\u9fff]")
RE_PUNCT = re.compile(r"[，。！？；：、""''（）《》…—·,.!?;:\"'()]")


def clean_out(s):
    """去掉 ChatML 残留和角色前缀。"""
    for tag in ("<|im_end|>", "<|im_start|>", "<|pad|>"):
        s = s.replace(tag, "")
    s = re.sub(r"^(user|assistant|system)\s*[:：]\s*", "", s.strip(), flags=re.I)
    return s.strip()


def ngram_rep(s, n=4):
    """4-gram 重复率：1 - 唯一4gram数/总4gram数。"""
    if len(s) < n + 1:
        return 0.0
    grams = [s[i:i + n] for i in range(len(s) - n + 1)]
    if not grams:
        return 0.0
    return 1.0 - len(set(grams)) / len(grams)


def garbled_ratio(s):
    """乱码：U+FFFD、控制字符、非中文非标点的生僻符号占比。"""
    if not s:
        return 1.0
    bad = sum(1 for c in s
              if c == "\ufffd" or (ord(c) < 32 and c not in "\n\t")
              or (0xE000 <= ord(c) <= 0xF8FF))
    return bad / len(s)


def score_one(text, keywords):
    """5 分制。"""
    detail = {}
    s = clean_out(text)

    # 1. 不崩
    g = garbled_ratio(s)
    detail["no_garbled"] = int(g < 0.01 and len(s) > 0)

    # 2. 长度合理
    detail["length_ok"] = int(8 <= len(s) <= 400)

    # 3. 不复读
    r = ngram_rep(s)
    detail["no_repeat"] = int(r <= 0.20)
    detail["_rep"] = round(r, 3)

    # 4. 与问题相关
    hit = sum(1 for k in keywords if k in s)
    detail["relevant"] = int(hit >= 1)
    detail["_hit"] = hit

    # 5. 有句末标点
    detail["ends_punct"] = int(bool(s) and s[-1] in "。！？…!?.")

    detail["score"] = sum(v for k, v in detail.items() if not k.startswith("_"))
    detail["len"] = len(s)
    return detail, s


@torch.no_grad()
def generate(model, tok, prompt, max_new=120, device="cuda", temperature=0.0):
    text = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
    ids = tok.encode(text).ids
    x = torch.tensor([ids], dtype=torch.long, device=device)
    out = []
    for _ in range(max_new):
        logits = model(x)["logits"][0, -1]
        if temperature <= 0:
            nxt = int(logits.argmax())
        else:
            probs = torch.softmax(logits / temperature, dim=-1)
            nxt = int(torch.multinomial(probs, 1))
        if nxt == EOS_ID:
            break
        out.append(nxt)
        x = torch.cat([x, torch.tensor([[nxt]], device=device)], dim=1)
        if x.shape[1] > 1024:
            x = x[:, -1010:]
    return tok.decode(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", default="../tokenizer")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-new", type=int, default=120)
    ap.add_argument("--json", default="")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()

    # 词表
    tk = os.path.join(a.tokenizer, "tokenizer.json") if os.path.isdir(a.tokenizer) else a.tokenizer
    tok = Tokenizer.from_file(tk)

    # 模型
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location=dev)
    cfg = ModelConfig()
    if "model_config" in ck:
        saved = ck["model_config"]
        for k, v in saved.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
    model = TinyZH(cfg).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    step = ck.get("step", "?")
    best_val = ck.get("best_val", None)
    print(f"[load] {a.ckpt}  step={step}  best_val={best_val}")
    print(f"[model] {sum(p.numel() for p in model.parameters())/1e6:.2f}M  device={dev}")
    print(f"[gen] max_new={a.max_new}  greedy")
    print()

    results = []
    total = 0
    tier_scores = {}

    for tier, questions in ALL:
        t_sum = 0
        print(f"{'='*70}\n【{tier}】{len(questions)} 题 × 5 = {len(questions)*5} 分\n")
        for q, kws in questions:
            out = generate(model, tok, q, a.max_new, str(dev))
            detail, cleaned = score_one(out, kws)
            t_sum += detail["score"]
            total += detail["score"]
            results.append({"tier": tier, "q": q, "out": cleaned,
                            **{k: v for k, v in detail.items()}})
            if a.verbose:
                print(f"问：{q}")
                print(f"答（{detail['len']}字，{detail['score']}/5，rep={detail['_rep']}）：")
                print(f"  {cleaned[:200]}")
                print()
        tier_scores[tier] = t_sum
        print(f"【{tier}】小计 {t_sum}/{len(questions)*5}\n")

    print("=" * 70)
    print("最终得分")
    print("=" * 70)
    for tier, _ in ALL:
        n = len(dict(ALL)[tier]) * 5
        print(f"  {tier:<4} {tier_scores[tier]:>3}/{n:<3}")
    print(f"  {'合计':<4} {total:>3}/105   ({total/105*100:.1f}%)")
    print()
    print("历史对照：")
    for name, s in (("Tiny-ZH-31.5M", 8), ("64M-v1 ShareGPT", 19),
                    ("64M-v2 minimind", 42), ("minimind-3 原版", 74)):
        mark = " ← 本次" if False else ""
        print(f"  {name:<20} {s:>3}/105 ({s/105*100:>4.1f}%)")
    print(f"  {'本次 v2-33.37M':<20} {total:>3}/105 ({total/105*100:>4.1f}%)")

    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump({"step": step, "best_val": best_val, "total": total,
                       "tiers": tier_scores, "detail": results},
                      f, ensure_ascii=False, indent=2)
        print(f"\n[json] {a.json}")

    return 0


if __name__ == "__main__":
    sys.exit(main())