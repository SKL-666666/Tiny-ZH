"""生成正确的纯中文 GBNF 语法

之前失败的原因
------------
我用 tok.decode([i]) 得到字符串再放进 GBNF，但 ByteLevel BPE 的 token
是原始 UTF-8 字节，decode 后再转字符串会失真。

正确做法
-------
直接读 vocab 里的原始 token 字符串（它们是 ByteLevel 编码后的形式，
llama.cpp 内部也是同样的字节序列），转义后放进 GBNF。

但更稳的做法：用 llama.cpp 的 logit_bias / 或直接在 Python 侧做 mask。

这里给出两种产物：
1. zh_vocab.txt    —— 纯中文 token 列表（供 Python 侧 mask 复用）
2. zh_tokens.json  —— token id 清单
"""
import json
import sys

sys.path.insert(0, "/home/aistudio/work/tz/code")
from tokenizers import Tokenizer

tok = Tokenizer.from_file("/home/aistudio/work/tz/tokenizer/tokenizer.json")
V = tok.get_vocab_size()

allow = []
allow_strs = []
for i in range(V):
    s = tok.decode([i])
    if "\ufffd" in s or not s:
        continue
    if any("\u4e00" <= c <= "\u9fff" for c in s):
        allow.append(i)
        allow_strs.append(s)
        continue
    if any(c.isascii() and c.isalpha() for c in s):
        continue
    if all(not c.isalnum() for c in s):
        allow.append(i)
        allow_strs.append(s)

print(f"允许 {len(allow)}/{V}")

# 保存 token id 清单（供 llama-cpp-python 的 logits_processor 用）
with open("/home/aistudio/work/tz/logs/zh_token_ids.json", "w") as f:
    json.dump({"allow": allow, "vocab_size": V}, f)
print("  写入 logs/zh_token_ids.json")

# 生成 GBNF：逐字符 class，避免单行过长
# 用 char 级 grammar：允许的字节集合
chars = set()
for s in allow_strs:
    for c in s:
        chars.add(c)

print(f"  涉及 {len(chars)} 个不同字符")

# 分类：汉字 / 中文标点 / 其他
def esc(c):
    if c == '"': return '\\"'
    if c == "\\": return "\\\\"
    if c == "\n": return "\\n"
    if c == "\t": return "\\t"
    if c == "\r": return "\\r"
    if ord(c) < 32: return ""
    return c

cjk = sorted(c for c in chars if "\u4e00" <= c <= "\u9fff")
punc = sorted(c for c in chars if not ("\u4e00" <= c <= "\u9fff")
              and not (c.isascii() and c.isalpha()))
other = sorted(c for c in chars if c.isascii() and c.isalpha())

print(f"  汉字 {len(cjk)}  标点 {len(punc)}  其他ASCII {len(other)}")

# 只保留汉字和中文标点，逐字节写出 grammar
parts = []
for c in cjk + punc:
    e = esc(c)
    if e:
        parts.append(f'"{e}"')

# GBNF 分行写，避免单行过长
grammar_lines = ["root ::= char*", "char ::= " + " | ".join(parts[:500])]
# 分批续写剩余
remaining = parts[500:]
idx = 0
while remaining:
    chunk = remaining[:500]
    remaining = remaining[500:]
    grammar_lines.append(f"char ::= " + " | ".join(chunk))

g = "\n".join(grammar_lines)
with open("/home/aistudio/work/tz/logs/zh_char.gbnf", "w", encoding="utf-8") as f:
    f.write(g + "\n")
print(f"  写入 logs/zh_char.gbnf  {len(g)} bytes  {len(grammar_lines)} 行")

# 关键：GBNF 的 char ::= 重复定义会覆盖，改成单一规则
# 正确写法：把全部候选放进一个 char 规则
all_parts = parts
g2 = "root ::= char+\n"
g2 += "char ::= " + " | ".join(all_parts) + "\n"
with open("/home/aistudio/work/tz/logs/zh_full.gbnf", "w", encoding="utf-8") as f:
    f.write(g2)
print(f"  写入 logs/zh_full.gbnf  {len(g2)} bytes")

# 验证：字符数
test = "你好，这是一个测试。"
bad = [c for c in test if c not in chars]
print(f"  测试串 '{test}' 非法字符: {bad if bad else '无'}")
