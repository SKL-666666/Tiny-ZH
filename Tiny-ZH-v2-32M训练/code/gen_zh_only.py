"""纯中文解码：在 logits 上屏蔽所有非中文 token

原理
----
词表 6400 个 token，其中：
  4462 含汉字      ← 允许
   181 纯标点      ← 允许
  1140 含 ASCII 字母 ← 屏蔽
    93 其他 ASCII   ← 屏蔽
   520 不完整字节   ← 屏蔽（显示为 �）

把这些 id 的 logits 设为 -inf，模型物理上无法输出它们。

注意：不屏蔽 user/assistant 等模板词
如果 prompt 里需要它们（比如 ChatML），输出侧屏蔽即可，
输入侧的 token 不受影响（我们只改生成时的 logits）。
"""
import sys

import torch
from tokenizers import Tokenizer

sys.path.insert(0, "/home/aistudio/work/tz/code")
from config import ModelConfig, EOS_ID
from model import TinyZH

TOK_PATH = "/home/aistudio/work/tz/tokenizer/tokenizer.json"
CKPT = "/home/aistudio/work/tz/out/pretrain/best.pt"


def build_zh_mask(tok, allow_punct=True, allow_digit=False):
    """返回允许的 token id 列表。"""
    V = tok.get_vocab_size()
    allow = []
    for i in range(V):
        s = tok.decode([i])
        if "\ufffd" in s:            # 不完整字节
            continue
        if not s:                    # 空
            continue
        has_cjk = any("\u4e00" <= c <= "\u9fff" for c in s)
        has_alpha = any(c.isascii() and c.isalpha() for c in s)
        if has_cjk:
            allow.append(i)
        elif has_alpha:
            continue                 # 含英文，禁
        elif all(not c.isalnum() for c in s):
            if allow_punct:
                allow.append(i)      # 纯标点/空白
        elif allow_digit and all(c.isdigit() or not c.isalnum() for c in s):
            allow.append(i)
        # 其他 ASCII 禁
    return allow


def main():
    tok = Tokenizer.from_file(TOK_PATH)
    ck = torch.load(CKPT, map_location="cpu")
    cfg = ModelConfig()
    model = TinyZH(cfg).cuda()
    model.load_state_dict(ck)
    model.eval()
    print(f"模型加载完成  params {sum(p.numel() for p in model.parameters()):,}")

    allow = build_zh_mask(tok, allow_punct=True, allow_digit=False)
    V = tok.get_vocab_size()
    print(f"词表 {V}，允许输出 {len(allow)} 个（{len(allow)/V*100:.1f}%）")
    print(f"屏蔽 {V - len(allow)} 个")

    # 建 mask 张量
    allow_mask = torch.full((V,), float("-inf"), device="cuda")
    allow_mask[torch.tensor(allow, device="cuda")] = 0.0
    # EOS 必须允许
    allow_mask[EOS_ID] = 0.0

    @torch.no_grad()
    def gen(prompt, n=80, temp=0.0, top_p=0.9):
        ids = tok.encode(prompt).ids
        seq = torch.tensor([ids], dtype=torch.long, device="cuda")
        out = []
        for _ in range(n):
            logits = model(seq)["logits"][0, -1].float()
            logits = logits + allow_mask            # 屏蔽
            if temp <= 0:
                nxt = int(logits.argmax())
            else:
                lg = logits / temp
                sp, si = torch.topk(torch.softmax(lg, -1), 40)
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

    TESTS = [
        "人工智能是计算机科学的",
        "今天天气很好，我们一起去",
        "他走进房间，看见",
        "中国的首都是",
        "学习一门新的语言需要",
        "春天来了，公园里的花",
        "这本书讲的是",
        "如果你想吃火锅，可以",
        "夜色渐渐深了，",
        "早上起床后应该",
    ]

    def rep4(s):
        if len(s) < 5: return 0.0
        g = [s[i:i+4] for i in range(len(s)-3)]
        return 1 - len(set(g)) / len(g) if g else 0.0

    print("\n" + "=" * 76)
    print("【纯中文屏蔽 + 贪心解码】")
    print("=" * 76)
    reps = []
    for t in TESTS:
        s = gen(t, 80, 0.0)
        r = rep4(s)
        reps.append(r)
        has_en = any(c.isascii() and c.isalpha() for c in s)
        print(f"\n▸ {t}")
        print(f"  {s}")
        print(f"  [长度{len(s)} 复读{r:.2f} {'❌含英文字母' if has_en else '✓纯中文'}]")

    print("\n" + "=" * 76)
    print("【纯中文屏蔽 + 采样 temp=0.8】")
    print("=" * 76)
    for t in TESTS[:5]:
        s = gen(t, 80, 0.8)
        has_en = any(c.isascii() and c.isalpha() for c in s)
        print(f"\n▸ {t}")
        print(f"  {s}")
        print(f"  [{'❌含英文' if has_en else '✓纯中文'}]")

    print("\n" + "=" * 76)
    print(f"贪心平均复读率 {sum(reps)/len(reps):.3f}")
    print("=" * 76)


if __name__ == "__main__":
    main()
