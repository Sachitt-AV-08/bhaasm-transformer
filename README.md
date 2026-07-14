# BHAASM Transformer

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)

From-scratch decoder-only transformer language model with **RoPE**, **Grouped Query Attention (GQA)**, **SwiGLU** activations, and optional **Mixture of Experts (MoE)**.

## Architecture

| Component | Description |
|---|---|
| **Positional Encoding** | Rotary Position Embeddings (RoPE) — precomputed frequencies |
| **Attention** | GQA with optional QK LayerNorm, FlashAttention via `scaled_dot_product_attention` |
| **FFN** | SwiGLU with 8/3 hidden dimension ratio |
| **MoE** | 8 experts, top-2 routing, shared expert, load balance auxiliary loss |
| **Normalization** | RMSNorm (pre-attention + pre-FFN) |
| **Embedding** | Standard or factorized (ALBERT-style bottleneck) |
| **KV Cache** | Preallocated or dynamic for efficient autoregressive generation |

## Quickstart

```bash
# Install
pip install -e .

# Train a tiny model (10 steps, CPU)
python examples/train_tiny.py

# Or from the CLI
bhaasm-train --config configs/train_tiny.yaml

# Generate text
bhaasm-generate --checkpoint checkpoints/tiny_demo.pt --prompt "Hello"

# Count parameters
bhaasm-param-count --config tiny_test

# Build a dataset
bhaasm-build-dataset --generate --count 100
```

## Model Configs

| Config | Params | Layers | Heads | KV Heads | Embed dim |
|---|---|---|---|---|---|
| `tiny_test` | ~150K | 2 | 2 | 1 | 64 |
| `tiny_5m` | ~5.2M | 4 | 4 | 2 | 256 |
| `tiny_15m` | ~10.7M | 6 | 6 | 3 | 384 |
| `mid_33m` | ~33M | 10 | 8 | 4 | 512 |
| `mid_55m` | ~55M | 17 | 8 | 4 | 512 |

## Project Structure

```
bhaasm-transformer/
├── src/bhaasm/
│   ├── model/          # Transformer, attention, MoE, RoPE, RMSNorm, SwiGLU, KV cache
│   ├── tokenizer/      # BPE + char tokenizer (HuggingFace tokenizers backend)
│   ├── training/       # Training loop, checkpointing, loss, Adafactor optimizer
│   ├── inference/      # Generation, sampling, inference interface
│   ├── data/           # Dataset loading, dataset builder, intent dataset
│   └── eval/           # Evaluation metrics
├── configs/            # YAML training configs
├── examples/           # Quickstart training script
├── tests/              # Pytest test suite
└── data/               # Training data and tokenizer files
```

## License

Apache 2.0
