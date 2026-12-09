from bhaasm.model.config import MODEL_CONFIGS, ModelConfig, get_model_config

__all__ = [
    "ModelConfig", "get_model_config", "MODEL_CONFIGS",
    "CodaTransformer", "build_model", "KVCache",
    "CausalSelfAttention", "RMSNorm", "precompute_rope_frequencies",
    "apply_rope", "SwiGLU", "MoELayer", "MoEExpert",
    "estimate_parameters",
]

_LAZY_EXPORTS = {
    "CodaTransformer": ("bhaasm.model.transformer", "CodaTransformer"),
    "build_model": ("bhaasm.model.transformer", "build_model"),
    "KVCache": ("bhaasm.model.kv_cache", "KVCache"),
    "CausalSelfAttention": ("bhaasm.model.attention", "CausalSelfAttention"),
    "RMSNorm": ("bhaasm.model.rmsnorm", "RMSNorm"),
    "precompute_rope_frequencies": ("bhaasm.model.rope", "precompute_rope_frequencies"),
    "apply_rope": ("bhaasm.model.rope", "apply_rope"),
    "SwiGLU": ("bhaasm.model.swiglu", "SwiGLU"),
    "MoELayer": ("bhaasm.model.moe", "MoELayer"),
    "MoEExpert": ("bhaasm.model.moe", "MoEExpert"),
    "estimate_parameters": ("bhaasm.model.parameter_count", "estimate_parameters"),
}


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        import importlib

        mod_name, attr = _LAZY_EXPORTS[name]
        return getattr(importlib.import_module(mod_name), attr)
    raise AttributeError(f"module 'bhaasm.model' has no attribute {name!r}")
