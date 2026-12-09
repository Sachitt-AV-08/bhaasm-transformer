from __future__ import annotations

__all__ = [
    "BhaasmLlamaClient",
    "CodaNeuralInterface",
    "load_model",
    "generate_text",
    "sample_next_token",
    "run_generation",
]

_LAZY = {
    "BhaasmLlamaClient": ("bhaasm.inference.llama_runtime", "BhaasmLlamaClient"),
    "CodaNeuralInterface": ("bhaasm.inference.inference_interface", "CodaNeuralInterface"),
    "load_model": ("bhaasm.inference.inference_interface", "load_model"),
    "generate_text": ("bhaasm.inference.sampler", "generate_text"),
    "sample_next_token": ("bhaasm.inference.sampler", "sample_next_token"),
    "run_generation": ("bhaasm.inference.generate", "run_generation"),
}


def __getattr__(name: str):
    if name in _LAZY:
        import importlib

        mod_name, attr = _LAZY[name]
        return getattr(importlib.import_module(mod_name), attr)
    raise AttributeError(f"module 'bhaasm.inference' has no attribute {name!r}")
