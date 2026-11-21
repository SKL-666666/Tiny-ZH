"""Tiny-ZH-33.37M 全局配置（E3.1）。

目标：用 minimind-3 的 52% 参数（33.37M vs 63.9M）拿到相近分数。

架构依据（采自真实 config.json，非论文）
----------------------------------------
1. 窄而深 > 宽而浅。MobileLLM 实测 30 层/576 维打败 12 层/960 维，
   同参数量下更深更强。但同时总参数只有 33M，层数上限被 FFN 预算卡死：
   vocab 6400×512 = 3.28M（9.8%），30 层时每层只剩 1.0M，
   FFN 比值会压到 0.3×，模型失去表达力。9 层是 FFN≈3.25× 的极限。
2. FFN/hidden 取 3.25，落在文献实测区间 2.67–3.17 的略上方
   （MobileLLM-125M 2.67/30L、SmolLM2-135M 2.67/30L、Qwen3-0.6B 3.00/28L、
   minimind-3 3.17/8L）。33M 参数少，用略大的 FFN 补容量。
3. head_dim 固定 64（几乎所有现代小模型一致），num_heads=8 → hidden=512。
4. GQA 8:4，KV cache 减半。33M 模型部署在 CPU 上，KV cache 是关键。

参数量核算：33,367,552
-----------------------
  词嵌入   6400 × 512                          =  3,276,800
  每层     attn   q 512×512 + kv 2×(512×256) + o 512×512 = 786,432
           mlp    3 × 512 × 1664                            = 2,555,904
           norm   2 × 512                                   =     1,024
           小计                                             = 3,343,360
  9 层     = 30,090,240
  final norm 512
  合计     3,276,800 + 30,090,240 + 512 = 33,367,552
  —— 注：tied 时 embedding 与 lm_head 共享，PyTorch 只存一份，不重复计。

训练预算
--------
V100 32GB（无 bf16，走 fp16+GradScaler）。实测 31.5M @ seq256 = 85.5k tok/s，
64.8M @ seq1024/bs32 = 48.4k tok/s。33.37M @ seq512/bs32 预计 ≈ 90k tok/s。
"""
from dataclasses import dataclass, asdict, field


@dataclass
class ModelConfig:
    # ---- 词表 ----
    vocab_size: int = 6400

    # ---- 主干 ----
    hidden_size: int = 512
    num_layers: int = 9
    num_heads: int = 8
    num_kv_heads: int = 4
    head_dim: int = 64            # = hidden_size / num_heads
    intermediate_size: int = 1664  # SwiGLU 中间维，ffn/hidden = 3.25

    # ---- 位置编码 ----
    max_position_embeddings: int = 1024
    rope_theta: float = 1_000_000.0  # 33M 小模型用 1e6，长文外推更稳

    # ---- 归一化 ----
    rms_norm_eps: float = 1e-5

    # ---- 其他 ----
    tie_word_embeddings: bool = True
    initializer_range: float = 0.02
    dropout: float = 0.0

    def __post_init__(self):
        assert self.hidden_size == self.num_heads * self.head_dim, \
            f"hidden_size({self.hidden_size}) != num_heads*head_dim({self.num_heads * self.head_dim})"
        assert self.num_heads % self.num_kv_heads == 0

    def param_count(self) -> dict:
        v, d, l = self.vocab_size, self.hidden_size, self.num_layers
        hd, kv, fd = self.head_dim, self.num_kv_heads, self.intermediate_size
        emb = v * d
        attn = d * (self.num_heads * hd) + 2 * (d * (kv * hd)) + (self.num_heads * hd) * d
        mlp = 3 * d * fd
        norms = 2 * d
        per_layer = attn + mlp + norms
        total = emb + l * per_layer + d  # + final norm
        return {
            "embedding": emb,
            "per_layer": per_layer,
            "layers": l * per_layer,
            "final_norm": d,
            "total": total,
        }


@dataclass
class TrainConfig:
    # ---- 设备 ----
    device: str = "auto"          # auto / cuda / cpu
    dtype: str = "auto"           # auto / bf16 / fp16 / fp32

    # ---- 批大小 ----
    # V100 32GB 显存充裕；seq512 × bs32 约 8-10GB，可再放大到 bs48。
    micro_batch: int = 32
    grad_accum: int = 2           # 有效 batch = 64 序列 = 32,768 token
    seq_len: int = 512

    # ---- 优化 ----
    # 33M 小模型 + 大 token 量，lr 6e-4 已验证稳定（31.5M 用过）
    lr: float = 6e-4
    min_lr_ratio: float = 0.1
    warmup_ratio: float = 0.03
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0

    # ---- 训练控制 ----
    max_steps: int = -1           # -1 表示由数据量决定
    epochs: int = 1
    log_every: int = 20
    save_every: int = 400
    eval_every: int = 400
    time_budget_sec: int = 0      # >0 时到点优雅停止

    # ---- 其他 ----
    seed: int = 42
    num_workers: int = 2


# 默认实例
MODEL_CFG = ModelConfig()
TRAIN_CFG = TrainConfig()

# ---- 特殊 token ----
PAD_ID = 0
UNK_ID = 1
BOS_ID = 2      # <|im_start|>
EOS_ID = 3      # <|im_end|>
SPECIAL_TOKENS = ["<|pad|>", "<|unk|>", "<|im_start|>", "<|im_end|>"]

# ChatML 模板（和 minimind 一致）
CHAT_TEMPLATE = (
    "{% for m in messages %}"
    "{{ '<|im_start|>' + m['role'] + '\n' + m['content'] + '<|im_end|>' + '\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)


if __name__ == "__main__":
    pc = MODEL_CFG.param_count()
    print("== 参数量核算 ==")
    for k, v in pc.items():
        print(f"  {k:<12} {v:>12,}")
    print(f"\n合计 {pc['total'] / 1e6:.2f}M")
    print(f"FFN/hidden = {MODEL_CFG.intermediate_size / MODEL_CFG.hidden_size:.2f}")
    print(f"embedding 占比 = {pc['embedding'] / pc['total'] * 100:.1f}%")
