from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from bhaasm.model.config import ModelConfig
from bhaasm.model.kv_cache import KVCache
from bhaasm.model.rope import apply_rope


class CausalSelfAttention(nn.Module):
    """Grouped Query Attention (GQA) with Rotary Position Embeddings (RoPE).

    Supports KV-cache for efficient autoregressive generation. Uses GQA to reduce
    memory footprint by sharing KV heads across multiple query heads.
    """

    def __init__(self, config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.head_dim = config.head_dim
        self.n_rep = self.n_head // self.n_kv_head if self.n_kv_head > 0 else 1

        q_dim = config.n_embd
        k_dim = config.n_embd * self.n_kv_head // self.n_head if self.n_kv_head > 0 else config.n_embd
        v_dim = k_dim

        self.q_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.k_proj = nn.Linear(config.n_embd, k_dim, bias=False)
        self.v_proj = nn.Linear(config.n_embd, v_dim, bias=False)
        self.out = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.dropout = nn.Dropout(config.dropout)

        if config.qk_norm:
            self.q_norm = nn.LayerNorm(self.head_dim, elementwise_affine=False)
            self.k_norm = nn.LayerNorm(self.head_dim, elementwise_affine=False)
        else:
            self.q_norm = None
            self.k_norm = None

    def _split_heads(self, x: torch.Tensor, n_head: int) -> torch.Tensor:
        batch, seq_len, _ = x.shape
        return x.view(batch, seq_len, n_head, self.head_dim).transpose(1, 2)

    def _repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        if self.n_rep <= 1:
            return x
        batch, n_kv_head, seq_len, head_dim = x.shape
        return x[:, :, None, :, :].expand(batch, n_kv_head, self.n_rep, seq_len, head_dim).reshape(
            batch, n_kv_head * self.n_rep, seq_len, head_dim
        )

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        kv_cache: KVCache | None = None,
        start_pos: int = 0,
    ) -> torch.Tensor:
        batch, seq_len, _ = x.shape
        q = self._split_heads(self.q_proj(x), self.n_head)

        if self.n_kv_head > 0:
            k = self._split_heads(self.k_proj(x), self.n_kv_head)
            v = self._split_heads(self.v_proj(x), self.n_kv_head)
        else:
            k = self._split_heads(self.k_proj(x), self.n_head)
            v = self._split_heads(self.v_proj(x), self.n_head)

        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q = apply_rope(q, cos, sin, start_pos=start_pos)
        k = apply_rope(k, cos, sin, start_pos=start_pos)

        if kv_cache is not None:
            k, v = kv_cache.update(self.layer_idx, k, v)

        k = self._repeat_kv(k)
        v = self._repeat_kv(v)

        if kv_cache is None:
            y = F.scaled_dot_product_attention(
                q, k, v,
                is_causal=True,
                dropout_p=self.config.dropout if self.training else 0.0,
            )
        else:
            y = F.scaled_dot_product_attention(
                q, k, v,
                dropout_p=0.0,
                is_causal=False,
            )
        y = y.transpose(1, 2).contiguous().view(batch, seq_len, self.config.n_embd)
        return self.dropout(self.out(y))
