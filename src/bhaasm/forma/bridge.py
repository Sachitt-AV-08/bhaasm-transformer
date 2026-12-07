from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

_GRAMMAR_PATH = Path(__file__).resolve().parent / "forma_pipe.gbnf"

# Strict JSON GBNF schema for Orvima / Bhaasm tool calls
ORVIMA_TOOL_GBNF = r"""root ::= "{" ws "\"tool\"" ws ":" ws string "," ws "\"args\"" ws ":" ws obj ws "}" ws
obj  ::= "{" ws (pair ("," ws pair)*)? "}" ws
pair ::= string ":" ws val
val  ::= string | number | "true" | "false" | "null" | obj | arr
arr  ::= "[" ws (val ("," ws val)*)? "]" ws
string ::= "\"" ([^"\\] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F]{4}))* "\"" ws
number ::= "-"? ([0-9] | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)? ws
ws ::= [ \t\n\r]*
"""


def load_forma_gbnf() -> str:
    """Return the formal Forma-Pipe GBNF grammar for llama.cpp constrained decoding."""
    raw = _GRAMMAR_PATH.read_text(encoding="utf-8").replace("\r\n", "\n")
    joined: list[str] = []
    for line in raw.splitlines():
        if line.lstrip().startswith("|") and joined:
            joined[-1] += " " + line.strip()
        else:
            joined.append(line)
    return "\n".join(joined) + "\n"


@dataclass
class FormaResult:
    ok: bool
    watertight: bool
    non_manifold: int
    boundary_edges: int
    stdout: str
    stderr: str
    out_path: str | None = None
    render_path: str | None = None
    draw_path: str | None = None


class FormaBridge:
    """Wrapper over wrong-nebula/forma (`forma-3d`) for verified 3D generation."""

    def __init__(self, binary: str | None = None, unit: str = "mm") -> None:
        self.unit = unit
        self._cmd = self._resolve_cmd(binary)

    @staticmethod
    def _resolve_cmd(binary: str | None) -> list[str]:
        if binary:
            return [binary]
        for candidate in ("forma-3d", "forma"):
            hit = shutil.which(candidate)
            if hit:
                return [hit]
        npx = shutil.which("npx")
        if npx:
            return [npx, "-y", "forma-3d"]
        raise FileNotFoundError("Neither forma-3d, forma, nor npx was found on PATH.")

    def spec(self, topic: str | None = None, *, gbnf: bool = False) -> str:
        args = [*self._cmd, "spec"]
        if topic:
            args.extend(["--topic", topic])
        if gbnf:
            args.append("--gbnf")
        proc = subprocess.run(args, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr or proc.stdout)
        return proc.stdout

    def eval_strict(
        self,
        code: str,
        *,
        out_path: str | Path | None = None,
        render_path: str | Path | None = None,
        draw_path: str | Path | None = None,
        scene: bool = False,
        view: str = "quad",
        size: int = 512,
        unit: str | None = None,
    ) -> FormaResult:
        """Evaluate Forma-Pipe script strictly (watertightness & manifold verification)."""
        clean_code = code.lstrip("\ufeff")
        with tempfile.TemporaryDirectory(prefix="bhaasm_forma_") as tmp:
            script = Path(tmp) / "part.forma"
            script.write_text(clean_code, encoding="utf-8")
            cmd = [*self._cmd, "eval", "--strict", "--unit", unit or self.unit]
            if scene:
                cmd.append("--scene")
            if out_path:
                Path(out_path).parent.mkdir(parents=True, exist_ok=True)
                cmd.extend(["--out", str(out_path)])
            if render_path:
                Path(render_path).parent.mkdir(parents=True, exist_ok=True)
                cmd.extend(["--render", str(render_path), "--view", view, "--size", str(size)])
            if draw_path:
                Path(draw_path).parent.mkdir(parents=True, exist_ok=True)
                cmd.extend(["--draw", str(draw_path)])
            cmd.append(str(script))
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)

        wt = bool(re.search(r"\bWT=ok\b", proc.stdout))
        nm_match = re.search(r"\bNM=(\d+)\b", proc.stdout)
        b_match = re.search(r"\bB=(\d+)\b", proc.stdout)
        nm = int(nm_match.group(1)) if nm_match else (-1 if proc.returncode != 0 else 0)
        b_edges = int(b_match.group(1)) if b_match else (-1 if proc.returncode != 0 else 0)
        ok = proc.returncode == 0 and "ERR:" not in proc.stdout and "ERR:" not in proc.stderr
        return FormaResult(
            ok=ok,
            watertight=wt,
            non_manifold=nm,
            boundary_edges=b_edges,
            stdout=proc.stdout.strip(),
            stderr=proc.stderr.strip(),
            out_path=str(out_path) if out_path and ok else None,
            render_path=str(render_path) if render_path and ok else None,
            draw_path=str(draw_path) if draw_path and ok else None,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Forma-Pipe script via BHAASM FormaBridge.")
    parser.add_argument("file", nargs="?", help="Path to .forma file (or prints GBNF spec if omitted)")
    parser.add_argument("--gbnf", action="store_true", help="Print bundled Forma-Pipe GBNF grammar")
    parser.add_argument("--out", default=None, help="Optional export (.glb/.stl/.step/.3mf)")
    parser.add_argument("--render", default=None, help="Optional PNG render path")
    parser.add_argument("--unit", default=os.environ.get("BHAASM_FORMA_UNIT", "mm"))
    args = parser.parse_args()

    if args.gbnf or not args.file:
        print(load_forma_gbnf())
        return
    bridge = FormaBridge(unit=args.unit)
    res = bridge.eval_strict(Path(args.file).read_text(encoding="utf-8-sig"), out_path=args.out, render_path=args.render)
    print(json.dumps(res.__dict__, indent=2))


if __name__ == "__main__":
    main()
