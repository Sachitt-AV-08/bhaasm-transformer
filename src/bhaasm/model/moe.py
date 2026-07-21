from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class MoEExpert(nn.Module):
    """Single SwiGLU-based expert in a Mixture of Experts layer."""

    def __init__(self, dim: int, hidden_dim: int | None = None, dropout: float = 0.0) -> None:
        super().__init__()
        hidden_dim = hidden_dim or int(8 * dim / 3)
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(dim, hidden_dim, bias=False)
        self.w3 = nn.Linear(hidden_dim, dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w3(F.silu(self.w1(x)) * self.w2(x)))


class MoELayer(nn.Module):
    """Mixture of Experts layer with top-k routing and optional shared expert.

    Routes tokens to top-k experts via learned gating, with optional shared expert
    that processes all tokens for capacity guarantee. Includes load balancing loss.
    """

    def __init__(
        self,
        dim: int,
        num_experts: int = 8,
        top_k: int = 2,
        expert_hidden_dim: int | None = None,
        use_shared_expert: bool = True,
        shared_expert_ratio: float = 0.25,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.top_k = min(top_k, num_experts)
        self.dim = dim
        self.use_shared_expert = use_shared_expert

        self.router = nn.Linear(dim, num_experts, bias=False)
        self.experts = nn.ModuleList([
            MoEExpert(dim, hidden_dim=expert_hidden_dim, dropout=dropout)
            for _ in range(num_experts)
        ])

        if use_shared_expert:
            shared_dim = max(1, int(dim * shared_expert_ratio))
            self.shared_expert = MoEExpert(dim, hidden_dim=shared_dim, dropout=dropout)
            self.shared_gate = nn.Linear(dim, 1, bias=False)

        self._load_balance_loss = torch.tensor(0.0)

    def _top_k_gating(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.router(x)
        weights = F.softmax(logits, dim=-1, dtype=torch.float32)

        top_k_weights, top_k_indices = torch.topk(weights, self.top_k, dim=-1)
        top_k_weights = top_k_weights.to(x.dtype)

        mask = F.one_hot(top_k_indices, num_classes=self.num_experts).to(x.dtype)
        expert_counts = mask.sum(dim=(0, 1))

        tokens_per_expert = expert_counts / (x.size(0) * x.size(1))
        route_prob = weights.mean(dim=(0, 1))
        self._load_balance_loss = self.num_experts * (tokens_per_expert * route_prob).sum()

        return top_k_weights, top_k_indices, mask

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        top_k_weights, top_k_indices, _ = self._top_k_gating(x)

        flat_x = x.view(-1, D)
        flat_weights = top_k_weights.view(-1, self.top_k)
        flat_indices = top_k_indices.view(-1, self.top_k)

        out = torch.zeros_like(flat_x)

        for expert_idx in range(self.num_experts):
            mask = flat_indices == expert_idx
            token_mask = mask.any(dim=-1)
            token_positions = token_mask.nonzero(as_tuple=True)[0]
            if token_positions.numel() == 0:
                continue

            slot_mask = mask[token_positions]
            expert_weights = flat_weights[token_positions][slot_mask].unsqueeze(-1)
            expert_input = flat_x[token_positions]
            expert_out = self.experts[expert_idx](expert_input)
            out.index_add_(0, token_positions, expert_out * expert_weights)

        out = out.view(B, T, D)

        if self.use_shared_expert:
            shared_gate = torch.sigmoid(self.shared_gate(x))
            shared_out = self.shared_expert(x)
            out = out + shared_gate * shared_out

        return out

    def extra_repr(self) -> str:
        return f"num_experts={self.num_experts}, top_k={self.top_k}, shared={self.use_shared_expert}"
