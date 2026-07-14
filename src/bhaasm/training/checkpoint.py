from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


def save_checkpoint(
    path: Path | str,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    step: int,
    config: dict[str, Any],
    epoch: int | None = None,
    loss: float | None = None,
    best: bool = False,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
        "step": step,
        "config": config,
    }
    if epoch is not None:
        data["epoch"] = epoch
    if loss is not None:
        data["loss"] = loss
    if best:
        data["best"] = True
    if best and loss is not None:
        best_path = path.parent / f"best_{path.name}"
        data["best"] = True
        torch.save(data, best_path)
    torch.save(data, path)


def load_checkpoint(
    path: Path | str,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    checkpoint = torch.load(Path(path), map_location=map_location)
    state = checkpoint["model_state"]
    state = _remap_norm_keys_for_model(state, model)
    model.load_state_dict(_remap_fused_qkv(state, model))
    if optimizer is not None and checkpoint.get("optimizer_state"):
        try:
            optimizer.load_state_dict(checkpoint["optimizer_state"])
        except ValueError:
            pass
    return checkpoint


def _remap_norm_keys_for_model(
    state: dict[str, torch.Tensor],
    model: torch.nn.Module,
) -> dict[str, torch.Tensor]:
    model_keys = set(model.state_dict().keys())
    state_keys = set(state.keys())

    needs_split_norm = any(".attn_norm.weight" in key for key in model_keys) and any(
        ".norm.weight" in key for key in state_keys
    )
    if needs_split_norm:
        remapped = dict(state)
        for key, value in list(state.items()):
            if key.startswith("blocks.") and key.endswith(".norm.weight"):
                prefix = key[: -len(".norm.weight")]
                remapped[f"{prefix}.attn_norm.weight"] = value
                remapped[f"{prefix}.ffn_norm.weight"] = value.clone()
                remapped.pop(key, None)
        return remapped

    needs_merged_norm = any(".norm.weight" in key for key in model_keys) and any(
        ".attn_norm.weight" in key for key in state_keys
    )
    if needs_merged_norm:
        remapped = dict(state)
        for key, value in list(state.items()):
            if key.startswith("blocks.") and key.endswith(".attn_norm.weight"):
                prefix = key[: -len(".attn_norm.weight")]
                remapped[f"{prefix}.norm.weight"] = value
                remapped.pop(key, None)
                remapped.pop(f"{prefix}.ffn_norm.weight", None)
        return remapped

    return state


def _remap_fused_qkv(
    state: dict[str, torch.Tensor],
    model: torch.nn.Module,
) -> dict[str, torch.Tensor]:
    model_keys = set(model.state_dict().keys())
    has_fused = any("attn.qkv.weight" in key for key in state)
    needs_separate = any("attn.q_proj.weight" in key for key in model_keys)
    if not has_fused or not needs_separate:
        return state

    remapped = dict(state)
    for key, value in list(state.items()):
        if "attn.qkv.weight" not in key:
            continue
        prefix = key[: -len("qkv.weight")]
        n_embd = value.shape[0] // 3
        remapped[f"{prefix}q_proj.weight"] = value[:n_embd, :]
        remapped[f"{prefix}k_proj.weight"] = value[n_embd : 2 * n_embd, :]
        remapped[f"{prefix}v_proj.weight"] = value[2 * n_embd :, :]
        remapped.pop(key)

        if "attn.qkv.bias" in remapped:
            bias = remapped.pop(f"{prefix}qkv.bias")
            n_embd = bias.shape[0] // 3
            remapped[f"{prefix}q_proj.bias"] = bias[:n_embd]
            remapped[f"{prefix}k_proj.bias"] = bias[n_embd : 2 * n_embd]
            remapped[f"{prefix}v_proj.bias"] = bias[2 * n_embd:]

    return remapped
