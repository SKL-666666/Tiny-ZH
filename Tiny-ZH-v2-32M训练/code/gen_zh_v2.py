"""纯中文 + 采样 + no_repeat_ngram（无 repetition_penalty）"""
import sys
import torch
from tokenizers import Tokenizer
sys.path.insert(0, "/home/aistudio/work/tz/code")
from config import ModelConfig, EOS_ID
from model import TinyZH

tok = Tokenizer.from_file("/home/aistudio/work/tz/tokenizer/tokenizer.json")
ck = torch.load("/home/aistudio/work/tz/out/pretrain/best.pt", map_location="cpu")
cfg = ModelConfig()
model = TinyZH(cfg).cuda()
model.load_state_dict(ck)
model.eval()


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


allow = build_zh_mask(tok)
V = tok.get_vocab_size()
mask = torch.full((V,), float("-inf"), device="cuda")
mask[torch.tensor(allow, device="cuda")] = 0.0
mask[EOS_ID] = 0.0
print(f"允许 {len(allow)}/{V}  token")


@torch.no_grad()
def gen(prompt, n=100, temp=0.8, top_p=0.9, ng=5, patience_rep=3):
    """no_repeat_ngram 升级版：重复 ngram 后回退到更长屏蔽"""
    ids = tok.encode(prompt).ids
    seq = torch.tensor([ids], dtype=torch.long, device="cuda")
    out = []
    for _ in range(n):
        logits = model(seq)["logits"][0, -1].float() / temp
        logits = logits + mask

        # 分级 no_repeat_ngram：先禁 5-gram，重复多次后禁 4、3
        cur_ng = ng
        if len(out) > 40:
            # 检查最近是否高重复
            tail = out[-30:]
            for k in (5, 4, 3):
                grams = [tuple(tail[i:i+k]) for i in range(len(tail)-k+1)]
                if len(grams) > 0 and len(set(grams)) / len(grams) < 0.7:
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
    "互联网的出现改变了",
    "一个人要成功，",
]

def rep4(s):
    if len(s) < 5: return 0.0
    g = [s[i:i+4] for i in range(len(s)-3)]
    return 1 - len(set(g)) / len(g) if g else 0.0

print("=" * 78)
print("纯中文 + temp0.8 + 分级 no_repeat_ngram(5→4→3)")
print("=" * 78)
rs = []
for t in TESTS:
    s = gen(t, 100)
    r = rep4(s)
    rs.append(r)
    has_en = any(c.isascii() and c.isalpha() for c in s)
    flag = "❌英文" if has_en else f"✓中文 复读{r:.2f}"
    print(f"\n▸ {t}")
    print(f"  {s}")
    print(f"  [{len(s)}字 {flag}]")

print("\n" + "=" * 78)
print(f"平均复读率 {sum(rs)/len(rs):.3f}")
print(f"复读<0.2 的题数 {sum(1 for x in rs if x<0.2)}/{len(rs)}")
print("=" * 78)
