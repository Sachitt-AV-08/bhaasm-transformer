from __future__ import annotations

import argparse
from pathlib import Path

from bhaasm.inference.inference_interface import load_model


def run_generation(
    checkpoint_path: str,
    prompt: str,
    config_name: str = "tiny_5m",
    max_tokens: int = 80,
    temperature: float = 0.7,
    top_k: int = 40,
) -> str:
    interface = load_model(checkpoint_path, config_name=config_name)
    output = interface.generate(
        prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        top_k=top_k,
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate with a BHAASM checkpoint.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default="tiny_5m")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=40)
    args = parser.parse_args()

    output = run_generation(
        args.checkpoint, args.prompt, args.config,
        max_tokens=args.max_tokens, temperature=args.temperature, top_k=args.top_k,
    )
    print("Generated:")
    print(output)
    print()

    interface = load_model(args.checkpoint, config_name=args.config)
    intent = interface.classify_intent(args.prompt)
    print(f"Classified intent: {intent}")


if __name__ == "__main__":
    main()
