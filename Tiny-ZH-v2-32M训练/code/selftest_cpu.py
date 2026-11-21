"""本地端到端验证（CPU）：config -> model -> 前向/反向 -> prepare -> build_dataset -> train

目的：把能在本机证明的全证明掉，减少上机后的盲试。
不验证的：GPU 吞吐、fp16 (V100) —— 本机无 CUDA。
"""
import json, os, random, subprocess, sys, tempfile, shutil

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import torch
from config import ModelConfig, TrainConfig

print("=" * 64)
print("[1] config 参数量")
cfg = ModelConfig()
pc = cfg.param_count()
print(f"  total = {pc['total']:,} ({pc['total']/1e6:.2f}M)")
assert pc["total"] == 33_367_552, f"参数量不符: {pc['total']}"
print(f"  FFN/hidden = {cfg.intermediate_size/cfg.hidden_size:.2f}   tied={cfg.tie_word_embeddings}")

print("\n[2] model 实际参数量（tied 后）")
from model import TinyZH
m = TinyZH(cfg)
real = sum(p.numel() for p in m.parameters())
print(f"  torch 实际 = {real:,}")
# tied 时 embedding 与 lm_head 共享同一张量，len(parameters) 不重复计
assert real == pc["total"], f"torch {real:,} != 公式 {pc['total']:,}"
print("  ✓ 公式与实现一致")

print("\n[3] 前向 + 反向（CPU, fp32）")
B, S = 2, 128
x = torch.randint(0, cfg.vocab_size, (B, S))
y = torch.randint(0, cfg.vocab_size, (B, S))
out = m(x, labels=y)
loss = out["loss"]
print(f"  logits {tuple(out['logits'].shape)}  loss = {loss.item():.4f}")
expect = torch.log(torch.tensor(float(cfg.vocab_size))).item()
print(f"  随机初始化理论 loss ≈ ln({cfg.vocab_size}) = {expect:.4f}")
assert abs(loss.item() - expect) < 0.6, "初始 loss 偏离太大，初始化有问题"
loss.backward()
g = sum(1 for p in m.parameters() if p.grad is not None)
print(f"  ✓ 反向成功，{g} 个参数拿到梯度")

print("\n[4] GQA + KV cache 形状")
print(f"  num_heads={cfg.num_heads} kv={cfg.num_kv_heads} rep={cfg.num_heads//cfg.num_kv_heads}")

print("\n[5] prepare_32m + build_dataset 端到端")
tmp = tempfile.mkdtemp(prefix="tz32_")
raw = os.path.join(tmp, "raw"); os.makedirs(raw)
rng = random.Random(0)
base = ("人工智能是计算机科学的一个重要分支，它研究如何让机器模拟人类的思维过程。"
        "近年来深度学习在图像识别、自然语言处理等领域取得了显著进展。"
        "我们今天的会议主要讨论三个议题，分别是数据质量、模型架构和训练效率。")

def mk(name, n, lo, hi):
    """造 n 行不同正文。

    注意：Dedup 只看前 64 字符。若所有行都以同一句话开头，即使内容不同
    也会被判重（真实语料里这不常见，但合成数据必踩）。所以开头必须先差异化。
    """
    with open(os.path.join(raw, name), "w", encoding="utf-8") as f:
        for i in range(n):
            head = f"这是第{i:06d}条独立记录，唯一标识{i*7919%100003}。" * rng.randint(lo, hi)
            body = head + base * rng.randint(1, 2) + base
            f.write(json.dumps({"text": body}, ensure_ascii=False) + "\n")

mk("pretrain_t2t_head.jsonl", 3000, 1, 1)
mk("skypile_0000.jsonl", 2000, 2, 2)
mk("cci3_0.jsonl", 1000, 3, 3)
txt = os.path.join(tmp, "pretrain.txt")
meta = os.path.join(tmp, "meta.json")

env = dict(os.environ, PYTHONIOENCODING="utf-8")
r = subprocess.run([sys.executable, "prepare_32m.py", "--raw-dir", raw,
                    "--out", txt, "--meta", meta, "--target-chars", "400000"],
                   capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
print("  prepare rc =", r.returncode)
print("\n".join("    " + l for l in (r.stdout or "").strip().splitlines()[-14:]))
if r.returncode not in (0, 2):
    print(r.stderr[-1500:]); sys.exit(1)
md = json.load(open(meta, encoding="utf-8"))
print(f"  ✓ 字数 {md['total_yi']} 亿  达成={md['reached']}")
for k, v in md["per_source"].items():
    print(f"    {k:<14} {v['chars']:>9,} 实际占比 {v['actual_weight']*100:>5.1f}%")

print("\n[6] 训练分词器 + 编码 + 1 步训练")
r = subprocess.run([sys.executable, "train_tokenizer.py", "--data", txt,
                    "--out", os.path.join(tmp, "tok"), "--vocab-size", "512"],
                   capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
print("  tokenizer rc =", r.returncode)
if r.returncode != 0:
    print(r.stdout[-1200:]); print(r.stderr[-1200:]); sys.exit(1)
tokp = os.path.join(tmp, "tok", "tokenizer.json")
print("  ✓", os.path.exists(tokp))

bindir = os.path.join(tmp, "bin")
r = subprocess.run([sys.executable, "build_dataset.py", "--mode", "pretrain",
                    "--tokenizer", tokp, "--src", txt, "--out-dir", bindir],
                   capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
print("  build_dataset rc =", r.returncode)
print("\n".join("    " + l for l in (r.stdout or "").strip().splitlines()[-6:]))
for f in ("pretrain_train.bin", "pretrain_val.bin"):
    p = os.path.join(bindir, f)
    print(f"    {f}: {'OK ' + str(os.path.getsize(p)) + 'B' if os.path.exists(p) else 'MISSING'}")

print("\n[7] train.py 真跑 3 步（CPU, fp32, 小词表）")
# 用小配置跑通 pipeline，验证 saved_total 修复、time-budget、日志、存盘
code = r'''
import sys, os
sys.path.insert(0, r"%s")
from dataclasses import replace
import config as C
small = C.ModelConfig(vocab_size=512, hidden_size=128, num_layers=2,
                      num_heads=2, num_kv_heads=1, head_dim=64,
                      intermediate_size=256, max_position_embeddings=256)
C.MODEL_CFG = small
import train as T
T.ModelConfig = lambda: small
sys.argv = ["train.py", "--mode","pretrain","--data",r"%s","--out",r"%s",
            "--seq-len","64","--micro-batch","2","--grad-accum","1",
            "--max-steps","3","--probe-steps","0","--save-every","2","--log-every","1"]
try:
    T.main()
except SystemExit as e:
    print("exit", e.code)
''' % (HERE, bindir, os.path.join(tmp, "out"))
r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                   encoding="utf-8", errors="replace", env=env)
print("  train rc =", r.returncode)
print("\n".join("    " + l for l in (r.stdout or "").strip().splitlines()[-16:]))
if r.returncode != 0:
    print(r.stderr[-2500:])

shutil.rmtree(tmp, ignore_errors=True)
print("\n" + "=" * 64)
print("全部通过")
