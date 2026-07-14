from __future__ import annotations

import torch
from torch.nn import functional as F


def causal_lm_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_index: int = 0,
    label_smoothing: float = 0.0,
    z_loss_coef: float = 0.0,
) -> torch.Tensor:
    loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        ignore_index=ignore_index,
        label_smoothing=label_smoothing,
    )
    if z_loss_coef > 0.0:
        log_z = torch.logsumexp(logits, dim=-1)
        z_loss = (log_z**2).mean() * z_loss_coef
        loss = loss + z_loss
    return loss
