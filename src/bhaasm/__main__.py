"""Allow running as: python -m bhaasm <command>"""
from __future__ import annotations

import importlib
import sys

COMMANDS: dict[str, str] = {
    "train": "bhaasm.training.train:main",
    "generate": "bhaasm.inference.generate:main",
    "param-count": "bhaasm.model.parameter_count:main",
    "build-dataset": "bhaasm.data.build_dataset:main",
}


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print(f"Usage: python -m bhaasm <{'|'.join(COMMANDS)}>")
        sys.exit(1)
    cmd = sys.argv[1]
    module_path = COMMANDS[cmd]
    module_name, func_name = module_path.split(":")
    module = importlib.import_module(module_name)
    getattr(module, func_name)()


if __name__ == "__main__":
    main()
