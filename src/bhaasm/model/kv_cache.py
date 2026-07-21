from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class KVCache:
    """Key-Value cache for efficient autoregressive generation.

    Stores projected keys and values from previous positions to avoid recomputation.
    Supports both lazy (empty) and pre-allocated initialization strategies.
    Use empty() for variable-length generation, prealloc() for fixed-maxlen batches.
    """

    keys: list[torch.Tensor | None] = None
    values: list[torch.Tensor | None] = None
    _max_len: int = 0

    @classmethod
    def empty(cls, n_layer: int) -> KVCache:
        """Create empty cache (grows dynamically via concatenation)."""
        return cls(keys=[None] * n_layer, values=[None] * n_layer)

    @classmethod
    def prealloc(cls, n_layer: int, batch: int, n_head: int, head_dim: int, max_len: int, device: torch.device) -> KVCache:
        """Pre-allocate fixed-size cache (more efficient for known max length)."""
        keys = [torch.zeros(batch, n_head, max_len, head_dim, device=device) for _ in range(n_layer)]
        values = [torch.zeros(batch, n_head, max_len, head_dim, device=device) for _ in range(n_layer)]
        return cls(keys=keys, values=values, _max_len=max_len)

    def update(self, layer_idx: int, key: torch.Tensor, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Append new KV pair and return the full cached sequence for this layer."""
        old = self.keys[layer_idx]
        if old is None:
            self.keys[layer_idx] = key
            self.values[layer_idx] = value
            return key, value
        start = self.length()
        seq_len = key.size(2)
        end = start + seq_len
        if end <= self._max_len:
            self.keys[layer_idx][:, :, start:end] = key
            self.values[layer_idx][:, :, start:end] = value
            return self.keys[layer_idx][:, :, :end], self.values[layer_idx][:, :, :end]
        old_key, old_val = old, self.values[layer_idx]
        new_key = torch.cat([old_key, key], dim=2)
        new_val = torch.cat([old_val, value], dim=2)
        self.keys[layer_idx] = new_key
        self.values[layer_idx] = new_val
        return new_key, new_val

    def length(self) -> int:
        """Return current sequence length in the cache."""
        first = self.keys[0] if self.keys else None
        return 0 if first is None else int(first.size(2))
