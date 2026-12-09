from __future__ import annotations

from bhaasm.model.config import MODEL_CONFIGS, ModelConfig, get_model_config

__all__ = ["CodaTransformer", "build_model", "ModelConfig", "get_model_config", "MODEL_CONFIGS"]


def __getattr__(name: str):
    if name in ("CodaTransformer", "build_model"):
        from bhaasm.model.transformer import CodaTransformer, build_model

        return CodaTransformer if name == "CodaTransformer" else build_model
    raise AttributeError(f"module 'bhaasm' has no attribute {name!r}")
