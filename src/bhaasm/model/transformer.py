from __future__ import annotations

from functools import partial

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from bhaasm.model.attention import CausalSelfAttention
from bhaasm.model.config import ModelConfig, get_model_config
from bhaasm.model.kv_cache import KVCache
from bhaasm.model.moe import MoELayer
from bhaasm.model.rmsnorm import RMSNorm
from bhaasm.model.rope import precompute_rope_frequencies
from bhaasm.model.swiglu import SwiGLU


class TransformerBlock(nn.Module):
    """Single transformer block with attention + FFN (or MoE).

    Uses pre-norm with RMSNorm, SwiGLU activation, and optional Mixture of Experts
    on alternating layers. Supports gradient checkpointing during training.
    """

    def __init__(self, config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.attn_norm = RMSNorm(config.n_embd, config.rms_norm_eps)
        self.ffn_norm = RMSNorm(config.n_embd, config.rms_norm_eps)
        self.attn = CausalSelfAttention(config, layer_idx)

        use_moe = config.use_moe and (layer_idx % 2 == 1)
        if use_moe:
            self.ffn = MoELayer(
                dim=config.n_embd,
                num_experts=config.num_experts,
                top_k=config.moe_top_k,
                use_shared_expert=config.moe_shared_expert,
            )
        else:
            self.ffn = SwiGLU(config.n_embd, dropout=config.dropout)
        self._use_checkpoint = False

    def _forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), cos, sin, kv_cache=None, start_pos=0)
        x = x + self.ffn(self.ffn_norm(x))
        return x

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        kv_cache: KVCache | None = None,
        start_pos: int = 0,
    ) -> torch.Tensor:
        if self.training and self._use_checkpoint and kv_cache is None:
            return checkpoint(self._forward, x, cos, sin, use_reentrant=False)
        x = x + self.attn(self.attn_norm(x), cos, sin, kv_cache=kv_cache, start_pos=start_pos)
        x = x + self.ffn(self.ffn_norm(x))
        return x


class CodaTransformer(nn.Module):
    """Decoder-only transformer with RoPE, GQA, SwiGLU, and optional MoE.

    Supports KV-cache for efficient autoregressive generation, embedding bottleneck
    for memory-efficient training, and progressive weight replacement for sovereignty.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config

        if config.emb_bottleneck > 0:
            self.token_embedding = nn.Embedding(config.vocab_size, config.emb_bottleneck)
            self.emb_proj = nn.Linear(config.emb_bottleneck, config.n_embd, bias=False)
            self.lm_head_bottleneck = nn.Linear(config.n_embd, config.emb_bottleneck, bias=False)
            self.lm_head = nn.Linear(config.emb_bottleneck, config.vocab_size, bias=False)
            if config.tie_embeddings:
                self.lm_head.weight = self.token_embedding.weight
        else:
            self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
            self.emb_proj = None
            self.lm_head_bottleneck = None
            self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
            if config.tie_embeddings:
                self.lm_head.weight = self.token_embedding.weight

        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(config, index) for index in range(config.n_layer)])
        self.norm = RMSNorm(config.n_embd, config.rms_norm_eps)
        cos, sin = precompute_rope_frequencies(config.head_dim, config.block_size, config.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self.emb_proj is not None:
            return self.emb_proj(self.token_embedding(input_ids))
        return self.token_embedding(input_ids)

    def _unembed(self, x: torch.Tensor) -> torch.Tensor:
        if self.lm_head_bottleneck is not None:
            x = self.lm_head_bottleneck(x)
            return self.lm_head(x)
        return self.lm_head(x)

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        kv_cache: KVCache | None = None,
        start_pos: int = 0,
    ) -> torch.Tensor:
        if input_ids.size(1) + start_pos > self.config.block_size:
            raise ValueError("sequence exceeds model block_size")
        x = self.drop(self._embed(input_ids))
        for block in self.blocks:
            x = block(x, self.rope_cos, self.rope_sin, kv_cache=kv_cache, start_pos=start_pos)
        return self._unembed(self.norm(x))

    def enable_gradient_checkpointing(self) -> None:
        for block in self.blocks:
            block._use_checkpoint = True

    def disable_gradient_checkpointing(self) -> None:
        for block in self.blocks:
            block._use_checkpoint = False


def build_model(config_name: str = "tiny_test", *, vocab_size: int | None = None) -> CodaTransformer:
    return CodaTransformer(get_model_config(config_name, vocab_size=vocab_size))
