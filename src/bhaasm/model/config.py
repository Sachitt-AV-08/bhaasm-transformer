from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    name: str
    vocab_size: int = 32000
    block_size: int = 256
    n_layer: int = 4
    n_head: int = 4
    n_kv_head: int = 0
    n_embd: int = 128
    emb_bottleneck: int = 0
    dropout: float = 0.0
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-5
    tie_embeddings: bool = True
    qk_norm: bool = False
    use_moe: bool = False
    num_experts: int = 8
    moe_top_k: int = 2
    moe_shared_expert: bool = True

    @property
    def head_dim(self) -> int:
        if self.n_embd % self.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        return self.n_embd // self.n_head

    @property
    def effective_vocab_size(self) -> int:
        return self.emb_bottleneck if self.emb_bottleneck > 0 else self.vocab_size


MODEL_CONFIGS: dict[str, ModelConfig] = {
    "tiny_test": ModelConfig(
        name="tiny_test",
        vocab_size=256,
        block_size=96,
        n_layer=2,
        n_head=2,
        n_kv_head=1,
        n_embd=64,
        dropout=0.0,
    ),
    "tiny_5m": ModelConfig(
        name="tiny_5m",
        vocab_size=32000,
        block_size=512,
        n_layer=4,
        n_head=4,
        n_kv_head=2,
        n_embd=256,
        dropout=0.0,
    ),
    "tiny_15m": ModelConfig(
        name="tiny_15m",
        vocab_size=32000,
        block_size=512,
        n_layer=6,
        n_head=6,
        n_kv_head=3,
        n_embd=384,
        dropout=0.0,
    ),
    "mid_55m": ModelConfig(
        name="mid_55m",
        vocab_size=32000,
        block_size=512,
        n_layer=17,
        n_head=8,
        n_kv_head=4,
        n_embd=512,
        emb_bottleneck=64,
        dropout=0.0,
        qk_norm=True,
    ),
    "mid_33m": ModelConfig(
        name="mid_33m",
        vocab_size=32000,
        block_size=512,
        n_layer=10,
        n_head=8,
        n_kv_head=4,
        n_embd=512,
        emb_bottleneck=64,
        dropout=0.0,
        qk_norm=True,
    ),
    "mid_500m": ModelConfig(
        name="mid_500m",
        vocab_size=32000,
        block_size=2048,
        n_layer=32,
        n_head=16,
        n_kv_head=8,
        n_embd=1024,
        dropout=0.0,
        rope_theta=500000.0,
        qk_norm=True,
    ),
    "bhaasm_2_2b": ModelConfig(
        name="bhaasm_2_2b",
        vocab_size=32000,
        block_size=8192,
        n_layer=44,
        n_head=32,
        n_kv_head=4,
        n_embd=2048,
        dropout=0.0,
        rope_theta=500000.0,
        tie_embeddings=False,
        qk_norm=False,
    ),
}


def get_model_config(name: str, *, vocab_size: int | None = None) -> ModelConfig:
    if name not in MODEL_CONFIGS:
        raise KeyError(f"unknown model config: {name}")
    config = MODEL_CONFIGS[name]
    if vocab_size is None:
        return config
    return ModelConfig(**{**config.__dict__, "vocab_size": vocab_size})
