from __future__ import annotations

import argparse

from bhaasm.model.config import MODEL_CONFIGS
from bhaasm.model.transformer import CodaTransformer


def estimate_parameters(config_name: str) -> int:
    config = MODEL_CONFIGS[config_name]
    if config.n_embd <= 256 and config.n_layer <= 4:
        return sum(param.numel() for param in CodaTransformer(config).parameters())
    ffn_hidden = int(8 * config.n_embd / 3)
    embedding = config.vocab_size * config.n_embd
    kv_dim = (config.n_embd * config.n_kv_head // config.n_head) if config.n_kv_head > 0 else config.n_embd
    attn_params = 2 * config.n_embd * config.n_embd + 2 * config.n_embd * kv_dim
    ffn_params = 3 * config.n_embd * ffn_hidden
    norm_params = 2 * config.n_embd
    per_layer = attn_params + ffn_params + norm_params
    output = 0 if config.tie_embeddings else config.vocab_size * config.n_embd
    final_norm = config.n_embd
    return int(embedding + config.n_layer * per_layer + output + final_norm)


def main() -> None:
    parser = argparse.ArgumentParser(description="Count BHAASM transformer parameters.")
    parser.add_argument("--config", default=None, help="Specific config name (default: all)")
    args = parser.parse_args()

    names = [args.config] if args.config else list(MODEL_CONFIGS.keys())
    for name in names:
        if name not in MODEL_CONFIGS:
            print(f"  Unknown config: {name}")
            continue
        count = estimate_parameters(name)
        print(f"  {name:20s} => {count:>10,} params ({count / 1_000_000:.2f}M)")


if __name__ == "__main__":
    main()
