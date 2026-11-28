"""过拟合检测器 —— 决定是否续训到 25x

判据（三条全部满足才算过拟合，才开始警惕）
  1. val 最近 3 次连续上升（单调）
  2. train/val gap 持续扩大（最近 3 次递增）
  3. train loss 仍在明显下降（说明在硬背训练集）

只有 1 单独出现 = 震荡，不是过拟合。
只有 3 单独出现 = 正常收敛。

用法: python3 check_overfit.py
返回码: 0=可以续训  1=建议停止
"""
import json
import sys

P = "/home/aistudio/work/tz/out/pretrain/train_log.jsonl"
rows = [json.loads(l) for l in open(P)]
tr = {r["step"]: r["loss"] for r in rows if "loss" in r}
va = [(r["step"], r["val_loss"]) for r in rows if "val_loss" in r]

print("=" * 62)
print("过拟合检测")
print("=" * 62)

print(f"\nval 最近 6 次:")
for s, v in va[-6:]:
    tl = tr.get(s) or tr.get(s - 50) or tr.get(s - 100)
    gap = (v - tl) if tl else None
    g = f"  gap {gap:+.4f}" if gap is not None else ""
    print(f"  step {s:>6}  val {v:.4f}{g}")

# 1. val 连续上升?
ups = 0
for i in range(len(va) - 1, 0, -1):
    if va[i][1] > va[i - 1][1]:
        ups += 1
    else:
        break
print(f"\n[1] val 连续上升次数: {ups}  {'⚠ 警戒' if ups >= 3 else '✓ 正常'}")

# 2. gap 扩大?
gaps = []
for s, v in va[-6:]:
    tl = tr.get(s) or tr.get(s - 50) or tr.get(s - 100)
    if tl:
        gaps.append(v - tl)
expanding = 0
for i in range(len(gaps) - 1, 0, -1):
    if gaps[i] > gaps[i - 1]:
        expanding += 1
    else:
        break
print(f"[2] gap 连续扩大次数: {expanding}  {'⚠ 警戒' if expanding >= 2 else '✓ 正常'}")
if gaps:
    print(f"    gap 序列: {[round(g,4) for g in gaps]}")

# 3. train 还在降?
recent_tr = [(s, tr[s]) for s in sorted(tr.keys())[-800:] if s in tr]
if len(recent_tr) >= 4:
    head = recent_tr[0][1]
    tail = sum(x[1] for x in recent_tr[-4:]) / 4
    drop = head - tail
    print(f"[3] recent train 降幅: {drop:+.4f}  "
          f"{'（仍在降）' if drop > 0.05 else '（已平）'}")
else:
    drop = 0
    print("[3] 数据不足")

# 判定
best_s, best_v = min(va, key=lambda x: x[1])
cur_v = va[-1][1]
print(f"\n最佳 val {best_v:.4f} @ step {best_s}")
print(f"当前 val {cur_v:.4f} @ step {va[-1][0]}  （差 {cur_v-best_v:+.4f}）")

overfit = (ups >= 3) and (expanding >= 2)
print()
if overfit:
    print("【判定】✗ 过拟合 —— 建议停止，进 SFT")
    sys.exit(1)
else:
    print("【判定】✓ 未过拟合 —— 可以续训到 25x")
    print(f"         当前 {cur_v:.4f}，距 3.60 还差 {cur_v-3.60:+.4f}")
    sys.exit(0)
