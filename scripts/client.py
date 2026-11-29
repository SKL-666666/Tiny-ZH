"""Tiny-ZH 33M 生产客户端 —— 三层约束已内置。

直接调 llama-server 而不带这些参数，会得到空回答/满屏英文/重复句。
原因见 serve_prod.sh 顶部注释。

用法
----
    from client import TinyZH
    m = TinyZH("http://127.0.0.1:8080")
    print(m.chat("你好，介绍一下你自己"))
"""
import json
import os
import urllib.request

_HERE = os.path.dirname(os.path.abspath(__file__))
_BIAS_FILE = os.path.join(_HERE, "en_logit_bias.json")

# 1) 英文 token 屏蔽：词表 6400 里有 1142 个英文 token，预训练占比过低学不好
_EN_BIAS = {}
if os.path.exists(_BIAS_FILE):
    with open(_BIAS_FILE, encoding="utf-8") as f:
        _EN_BIAS = json.load(f)

# 2) EOS 抑制：SFT 后 <|im_end|> 分概率 0.6~0.7，不压就空回答
_EOS_ID = 3

# 3) 重复抑制：实测 rep1.25 + dry1.2 把平均 4-gram 重复从 5.45 降到 3.25
PROD_PARAMS = {
    "temperature": 0.7,
    "top_p": 0.9,
    "top_k": 40,
    "repeat_penalty": 1.25,
    "repeat_last_n": 96,
    "dry_multiplier": 1.2,
    "dry_base": 1.75,
    "dry_allowed_length": 2,
    "n_predict": 160,
    "stop": ["<|im_end|>", "<|im_start|>"],
    "logit_bias": {**_EN_BIAS, str(_EOS_ID): False},
}


def chatml(prompt):
    """模型按 ChatML 训练，裸 prompt 会输出空。"""
    return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"


class TinyZH:
    def __init__(self, base_url="http://127.0.0.1:8080", params=None):
        self.url = base_url.rstrip("/") + "/completion"
        self.params = dict(PROD_PARAMS)
        if params:
            self.params.update(params)

    def chat(self, prompt, n_predict=None, timeout=300):
        body = {"prompt": chatml(prompt), "echo": False, "stream": False}
        body.update(self.params)
        if n_predict is not None:
            body["n_predict"] = n_predict
        req = urllib.request.Request(
            self.url, data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.loads(r.read().decode())
        return (d.get("content") or "").strip()


if __name__ == "__main__":
    import sys
    url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8080"
    m = TinyZH(url)
    for q in ["你好，请介绍一下你自己", "1+1等于几"]:
        print(f"\n问：{q}\n答：{m.chat(q)}")
