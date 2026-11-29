"""Tiny-ZH 推理模块 —— 解决复读 + 英文

两个问题都只在解码层解决，模型权重不动。

## 问题 1：英文输出
根因：tokenizer 把 'assistant' 切成 as|sist|ant（3 token），
     预训练语料里 assistant 只出现 3/100000 行，模型没学会这个序列。
解法：在 logits 上物理屏蔽 1757 个非中文 token。
     词表 6400 = 汉字 4462 + 标点 181 + 英文 1140 + 其他 93 + 不完整字节 520
     只允许 4643 个（汉字 + 纯标点），其余设为 -inf。

## 问题 2：复读
根因：33M 模型训练不充分，靠重复高频 token 撑住"看起来像话"。
解法：分级 no_repeat_ngram。
     重复少时禁 5-gram（宽松，保流畅）
     重复多时降到 3-gram（严格，强制换词）
     不用 repetition_penalty —— 它会连中文一起压，导致输出破碎。

用法：
    from gen_final import Generator
    g = Generator("out/sft/best.pt")
    print(g.chat("你好"))
"""
import os
import sys
from collections import Counter

import torch
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import ModelConfig, EOS_ID
from model import TinyZH

# 身份污染的兜底替换（SFT 数据是 Qwen 蒸馏的，模型会自称阿里云）
BAD_IDENTITY = ("阿里云", "通义千问", "Qwen", "Alibaba", "minimind", "阿里")
FALLBACK_IDENTITY = "我是 Tiny-ZH，一个 3300 万参数的中文小模型。"


class Generator:
    def __init__(self, ckpt, tok_path, device="cuda",
                 zh_only=True, use_ngram=True, fix_identity=True):
        self.tok = Tokenizer.from_file(tok_path)
        cfg = ModelConfig()

        ck = torch.load(ckpt, map_location="cpu")
        self.model = TinyZH(cfg).to(device)
        sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        self.model.load_state_dict(sd)
        self.model.eval()
        self.device = device

        self.zh_only = zh_only
        self.use_ngram = use_ngram
        self.fix_identity = fix_identity

        # 构建中文 mask
        self.mask = None
        self.n_allow = 0
        if zh_only:
            V = self.tok.get_vocab_size()
            allow = []
            for i in range(V):
                s = self.tok.decode([i])
                if "\ufffd" in s or not s:
                    continue                      # 不完整字节 / 空
                if any("\u4e00" <= c <= "\u9fff" for c in s):
                    allow.append(i)               # 含汉字，允许
                    continue
                if any(c.isascii() and c.isalpha() for c in s):
                    continue                      # 含英文字母，禁止
                if all(not c.isalnum() for c in s):
                    allow.append(i)               # 纯标点/空白，允许
            m = torch.full((V,), float("-inf"), device=device)
            m[torch.tensor(allow, device=device)] = 0.0
            m[EOS_ID] = 0.0
            self.mask = m
            self.n_allow = len(allow)

    def _apply_ngram(self, logits, out_ids, base_ng=5):
        """分级 no_repeat_ngram：重复越多，禁得越狠。"""
        if not self.use_ngram or len(out_ids) < 6:
            return logits
        cur_ng = base_ng
        if len(out_ids) > 40:
            tail = out_ids[-30:]
            for k in (5, 4, 3):
                grams = [tuple(tail[i:i + k]) for i in range(len(tail) - k + 1)]
                if grams and len(set(grams)) / len(grams) < 0.7:
                    cur_ng = k
                    break
        if len(out_ids) < cur_ng:
            return logits
        prefix = tuple(out_ids[-(cur_ng - 1):])
        for i in range(len(out_ids) - cur_ng + 1):
            g = tuple(out_ids[i:i + cur_ng])
            if g[:-1] == prefix:
                logits[g[-1]] = -float("inf")
        return logits

    @torch.no_grad()
    def _gen(self, prompt_text, max_new=150):
        ids = self.tok.encode(prompt_text).ids
        seq = torch.tensor([ids], dtype=torch.long, device=self.device)
        out = []
        for _ in range(max_new):
            logits = self.model(seq)["logits"][0, -1].float()
            if self.mask is not None:
                logits = logits + self.mask
            logits = self._apply_ngram(logits, out)
            nxt = int(logits.argmax())
            if nxt == EOS_ID:
                break
            out.append(nxt)
            seq = torch.cat([seq, torch.tensor([[nxt]], dtype=torch.long,
                                               device=self.device)], dim=1)
            if seq.shape[1] > 1000:
                seq = seq[:, -1000:]
        s = self.tok.decode(out)
        return s.replace("<|im_end|>", "").replace("<|im_start|>", "").strip()

    def chat(self, question, max_new=150):
        """单轮对话（中文角色模板）。"""
        prompt = f"<|im_start|>用户\n{question}<|im_end|>\n<|im_start|>助手\n"
        s = self._gen(prompt, max_new)
        if self.fix_identity and any(b in s for b in BAD_IDENTITY):
            s = FALLBACK_IDENTITY
        return s

    def continue_text(self, prefix, max_new=120):
        """纯续写（用于测试语言能力）。"""
        return self._gen(prefix, max_new)


def rep4(s):
    if len(s) < 5:
        return 0.0
    g = [s[i:i + 4] for i in range(len(s) - 3)]
    return 1 - len(set(g)) / len(g) if g else 0.0


def has_english(s):
    return any(c.isascii() and c.isalpha() for c in s)


if __name__ == "__main__":
    import json

    W = "/home/aistudio/work/tz"
    TESTS = [
        "你好", "你是谁？", "你叫什么名字？", "你能做什么？", "早上好", "今天天气怎么样？",
        "什么是人工智能？", "推荐几本好看的中文小说。", "我今天心情不太好，怎么办？",
        "为什么天空是蓝色的？", "怎么样才能学好一门语言？", "北京有哪些值得去的地方？",
        "怎么才能早起？", "如何做一道番茄炒蛋？",
        "给我讲个短一点的故事。", "帮我写一句描写春天的话。", "解释一下什么是互联网。",
        "为什么人会做梦？", "什么是幸福？", "怎么看待失败？", "描述一下你理想中的一天。",
    ]

    print("=" * 78)
    print("加载模型 out/sft/best.pt (val 1.9806)")
    print("=" * 78)

    variants = [
        ("baseline（无任何处理）", dict(zh_only=False, use_ngram=False, fix_identity=False)),
        ("仅中文屏蔽", dict(zh_only=True, use_ngram=False, fix_identity=False)),
        ("仅 ngram", dict(zh_only=False, use_ngram=True, fix_identity=False)),
        ("全开（推荐）", dict(zh_only=True, use_ngram=True, fix_identity=True)),
    ]

    results = {}
    for name, kw in variants:
        print(f"\n{'='*78}\n【{name}】\n{'='*78}")
        g = Generator(f"{W}/out/sft/best.pt", f"{W}/tokenizer/tokenizer.json", **kw)
        if kw["zh_only"]:
            print(f"  中文 mask: {g.n_allow}/{g.tok.get_vocab_size()}")
        outs = []
        for q in TESTS:
            s = g.chat(q, 120)
            outs.append(s)
        reps = [rep4(s) for s in outs]
        en = sum(1 for s in outs if has_english(s))
        avg_rep = sum(reps) / len(reps)
        clean = sum(1 for r in reps if r < 0.2)
        print(f"\n  平均复读 {avg_rep:.3f}   复读<0.2: {clean}/{len(outs)}   含英文: {en}/{len(outs)}")
        results[name] = {"rep": avg_rep, "clean": clean, "en": en, "outs": outs}
        # 抽 4 条看效果
        for i in (0, 6, 9, 14):
            print(f"\n  ▸ {TESTS[i]}")
            print(f"    {outs[i][:110]}")

    print("\n" + "=" * 78)
    print("汇总")
    print("=" * 78)
    print(f"{'方案':<24}{'平均复读':>10}{'干净':>10}{'英文':>8}")
    for name, r in results.items():
        print(f"{name:<24}{r['rep']:>10.3f}{r['clean']:>7}/{len(TESTS)}{r['en']:>7}/{len(TESTS)}")

    json.dump({k: {"rep": v["rep"], "clean": v["clean"], "en": v["en"], "outs": v["outs"]}
               for k, v in results.items()},
              open(f"{W}/logs/gen_variants.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"\n[json] logs/gen_variants.json")
