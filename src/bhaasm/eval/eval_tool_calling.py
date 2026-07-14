from __future__ import annotations

from pathlib import Path

from bhaasm.inference.inference_interface import load_model


def eval_tool_calling(checkpoint_path: str = "checkpoints/tiny_latest.pt") -> bool:
    interface = load_model(checkpoint_path)
    result = interface.suggest_tool_call("BHAASM, start demo mode")
    return bool(result and "<tool_call>" in result)


if __name__ == "__main__":
    print({"tool_calling_passed": eval_tool_calling()})
