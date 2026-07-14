from __future__ import annotations

import math
from typing import Iterable, Optional

import torch
from torch.optim import Optimizer


class Adafactor(Optimizer):
    def __init__(
        self,
        params: Iterable[torch.Tensor],
        lr: float = 1e-3,
        eps: tuple[float, float] = (1e-30, 1e-3),
        clip_threshold: float = 1.0,
        decay_rate: float = -0.8,
        beta1: Optional[float] = None,
        weight_decay: float = 0.0,
        scale_parameter: bool = True,
        relative_step: bool = True,
        warmup_init: bool = False,
    ):
        defaults = dict(
            lr=lr, eps=eps, clip_threshold=clip_threshold,
            decay_rate=decay_rate, beta1=beta1, weight_decay=weight_decay,
            scale_parameter=scale_parameter, relative_step=relative_step,
            warmup_init=warmup_init,
        )
        super().__init__(params, defaults)

    @torch.no_grad
    def step(self, closure=None):
        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("Adafactor does not support sparse gradients")

                state = self.state[p]
                grad_shape = grad.shape
                grad_dtype = grad.dtype

                factored = len(grad_shape) >= 2
                if factored:
                    if 'row' not in state:
                        state['row'] = torch.zeros(grad_shape[:-1], dtype=torch.float32, device=p.device)
                        state['col'] = torch.zeros(grad_shape[:-2] + grad_shape[-1:], dtype=torch.float32, device=p.device)
                    row, col = state['row'], state['col']
                else:
                    if 'v' not in state:
                        state['v'] = torch.zeros_like(grad, dtype=torch.float32)
                    v = state['v']

                state.setdefault('step', 0)
                step = state['step'] + 1
                state['step'] = step

                grad_sqr = (grad * grad).float() + group['eps'][0]
                decay_rate = group['decay_rate']

                if factored:
                    row_sqr = grad_sqr.mean(dim=-1, keepdim=False)
                    row.mul_(decay_rate).add_(row_sqr, alpha=1 - abs(decay_rate))

                    col_sqr = grad_sqr.mean(dim=-2, keepdim=False)
                    col.mul_(decay_rate).add_(col_sqr, alpha=1 - abs(decay_rate))

                    rms_row = row.mean(dim=-1, keepdim=True).sqrt()
                    rms_col = col.mean(dim=-2, keepdim=True).sqrt()
                    rms = (rms_row * rms_col).unsqueeze(-1)
                else:
                    v_sqr = grad_sqr.mean()
                    v.mul_(decay_rate).add_(v_sqr, alpha=1 - abs(decay_rate))
                    rms = v.sqrt().unsqueeze(-1)

                update = grad.float() / rms.clamp(min=group['eps'][1])

                clip = group['clip_threshold']
                update_scale = update.norm() / (grad.float().norm() * clip + 1e-30)
                update = update / (1 + update_scale)

                if group['relative_step']:
                    lr = max(group['lr'], 1e-3 / math.sqrt(step))
                    if group['warmup_init']:
                        lr = lr * min(1, step / 10000)
                else:
                    lr = group['lr']

                if group['scale_parameter']:
                    param_scale = p.norm() / (math.sqrt(p.numel()) + 1e-30)
                    lr = lr * param_scale.clamp(max=10)

                if group['weight_decay'] > 0:
                    p.mul_(1 - lr * group['weight_decay'])

                p.add_(update.to(p.dtype), alpha=-lr)

        return loss


def create_adafactor_optimizer(
    model: torch.nn.Module,
    lr: float = 3e-3,
    weight_decay: float = 0.01,
    clip_threshold: float = 1.0,
    beta1: Optional[float] = None,
) -> Adafactor:
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if 'bias' in name or 'norm' in name or 'layernorm' in name.lower():
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    return Adafactor(
        [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': no_decay_params, 'weight_decay': 0.0},
        ],
        lr=lr,
        clip_threshold=clip_threshold,
        beta1=beta1,
        relative_step=True,
        warmup_init=True,
    )
