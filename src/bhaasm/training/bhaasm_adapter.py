from __future__ import annotations

import logging
from pathlib import Path

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def download_bhaasm_core(save_dir: str = "models/bhaasm-core") -> bool:
    save_path = Path(save_dir)
    if (save_path / "model.safetensors").exists() or (save_path / "pytorch_model.bin").exists():
        logger.info(f"BHAASM Core already at {save_path}")
        return True

    try:
        from transformers import LlamaForCausalLM, LlamaTokenizer
    except ImportError:
        logger.warning("transformers not installed. Install with: pip install transformers")
        return False

    save_path.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading BHAASM Core weights...")
    try:
        model = LlamaForCausalLM.from_pretrained(
            "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
            torch_dtype=torch.float16,
            device_map="cpu",
        )
        tokenizer = LlamaTokenizer.from_pretrained(
            "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        )
        model.save_pretrained(save_dir)
        tokenizer.save_pretrained(save_dir)
        logger.info(f"BHAASM Core saved to {save_dir}")
        return True
    except Exception as e:
        logger.error(f"Failed to download BHAASM Core: {e}")
        return False


def load_bhaasm_core_weights(
    model: nn.Module,
    checkpoint_dir: str = "models/bhaasm-core",
    device: torch.device = torch.device("cpu"),
) -> bool:
    try:
        from transformers import LlamaForCausalLM
    except ImportError:
        logger.warning("transformers not installed, cannot load BHAASM Core")
        return False

    checkpoint_path = Path(checkpoint_dir)
    if not (checkpoint_path / "model.safetensors").exists() and not (checkpoint_path / "pytorch_model.bin").exists():
        logger.warning(f"BHAASM Core checkpoint not found at {checkpoint_dir}")
        return False

    try:
        tiny = LlamaForCausalLM.from_pretrained(
            str(checkpoint_path),
            torch_dtype=torch.float16,
            device_map="cpu",
        )
    except Exception as e:
        logger.error(f"Failed to load BHAASM Core checkpoint: {e}")
        return False

    tiny_sd = tiny.state_dict()
    model_sd = model.state_dict()

    mapping = _build_core_weight_mapping(tiny_sd, model_sd)
    loaded = 0
    skipped = 0

    for tiny_key, model_key in mapping.items():
        if tiny_key in tiny_sd and model_key in model_sd:
            t_weight = tiny_sd[tiny_key]
            m_weight = model_sd[model_key]
            if t_weight.shape == m_weight.shape:
                model_sd[model_key] = t_weight.to(device)
                loaded += 1
            else:
                min_dims = [min(a, b) for a, b in zip(t_weight.shape, m_weight.shape)]
                if len(t_weight.shape) == 1:
                    model_sd[model_key][:min_dims[0]] = t_weight[:min_dims[0]].to(device)
                    loaded += 1
                elif len(t_weight.shape) == 2:
                    model_sd[model_key][:min_dims[0], :min_dims[1]] = (
                        t_weight[:min_dims[0], :min_dims[1]].to(device)
                    )
                    loaded += 1
                else:
                    skipped += 1
        else:
            skipped += 1

    model.load_state_dict(model_sd, strict=False)
    logger.info(f"BHAASM Core weights loaded: {loaded} matched, {skipped} skipped")
    return loaded > 0


def _build_core_weight_mapping(tiny_sd: dict, model_sd: dict) -> dict[str, str]:
    mapping = {}

    patterns = {
        'embed_tokens.weight': 'token_embedding.weight',
        'norm.weight': 'final_norm.weight',
        'lm_head.weight': 'output_projection.weight',
        'input_layernorm.weight': 'attention_norm.weight',
        'post_attention_layernorm.weight': 'ffn_norm.weight',
    }

    for name in tiny_sd:
        if 'self_attn.q_proj.weight' in name:
            layer_num = _extract_core_layer_num(name)
            mapping[name] = f'transformer.layers.{layer_num}.attention.q_proj.weight'
        elif 'self_attn.k_proj.weight' in name:
            layer_num = _extract_core_layer_num(name)
            mapping[name] = f'transformer.layers.{layer_num}.attention.k_proj.weight'
        elif 'self_attn.v_proj.weight' in name:
            layer_num = _extract_core_layer_num(name)
            mapping[name] = f'transformer.layers.{layer_num}.attention.v_proj.weight'
        elif 'self_attn.o_proj.weight' in name:
            layer_num = _extract_core_layer_num(name)
            mapping[name] = f'transformer.layers.{layer_num}.attention.o_proj.weight'
        elif 'mlp.gate_proj.weight' in name:
            layer_num = _extract_core_layer_num(name)
            mapping[name] = f'transformer.layers.{layer_num}.ffn.gate.weight'
        elif 'mlp.up_proj.weight' in name:
            layer_num = _extract_core_layer_num(name)
            mapping[name] = f'transformer.layers.{layer_num}.ffn.up.weight'
        elif 'mlp.down_proj.weight' in name:
            layer_num = _extract_core_layer_num(name)
            mapping[name] = f'transformer.layers.{layer_num}.ffn.down.weight'

    for tiny_key, model_key in patterns.items():
        for name in tiny_sd:
            if name.endswith(tiny_key):
                mapping[name] = name.replace(
                    name.split('.')[0], ''
                ).lstrip('.')
                for m_name in model_sd:
                    if m_name.endswith(model_key):
                        mapping[name] = m_name
                        break

    return mapping


def _extract_core_layer_num(name: str) -> str:
    parts = name.split('.')
    for i, p in enumerate(parts):
        if p.isdigit():
            return p
    return '0'
