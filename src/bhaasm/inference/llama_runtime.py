from __future__ import annotations

import json
import os
import re
from typing import Any

import httpx

from bhaasm.forma.bridge import FormaBridge, FormaResult, ORVIMA_TOOL_GBNF, load_forma_gbnf


class BhaasmLlamaClient:
    """High-speed CUDA llama-server client with GBNF grammar enforcement."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str = "bhaasm-2.2b",
        timeout: float = 120.0,
    ) -> None:
        raw = (base_url or os.environ.get("ORVIMA_BHAASM_URL") or "http://127.0.0.1:8765").rstrip("/")
        self.root_url = raw[:-3] if raw.endswith("/v1") else raw
        self.v1_url = self.root_url + "/v1"
        self.model = model
        self.timeout = timeout

    def health(self) -> bool:
        try:
            r = httpx.get(f"{self.v1_url}/models", timeout=2.0)
            return r.status_code == 200
        except Exception:
            return False

    def complete_with_grammar(
        self,
        prompt: str,
        *,
        grammar: str,
        max_tokens: int = 256,
        temperature: float = 0.2,
    ) -> str:
        """Use llama-server /completion with native GBNF grammar constraint."""
        r = httpx.post(
            f"{self.root_url}/completion",
            json={
                "prompt": prompt,
                "grammar": grammar,
                "n_predict": max_tokens,
                "temperature": temperature,
                "stop": ["</s>", "<|im_end|>"],
            },
            timeout=self.timeout,
        )
        r.raise_for_status()
        return str(r.json().get("content", "")).strip()

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 512,
        temperature: float = 0.3,
        json_mode: bool = False,
        grammar: str | None = None,
        enable_thinking: bool = False,
        stop: list[str] | None = None,
    ) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if grammar:
            payload["grammar"] = grammar
        if stop:
            payload["stop"] = stop
        r = httpx.post(f"{self.v1_url}/chat/completions", json=payload, timeout=self.timeout)
        r.raise_for_status()
        return str(r.json()["choices"][0]["message"]["content"]).strip()

    def pick_orvima_tool(self, goal: str, snapshot_text: str) -> dict[str, Any]:
        """Fast single-step browser ref picker enforced by ORVIMA_TOOL_GBNF."""
        prompt = (
            "Pick exactly one Orvima browser tool JSON call for the goal.\n"
            f"Goal: {goal}\nSnapshot:\n{snapshot_text}\nJSON:"
        )
        raw = self.complete_with_grammar(prompt, grammar=ORVIMA_TOOL_GBNF, max_tokens=160, temperature=0.1)
        return json.loads(raw)

    def generate_forma_3d(
        self,
        description: str,
        *,
        out_path: str | None = None,
        render_path: str | None = None,
        max_repairs: int = 2,
    ) -> tuple[str, FormaResult]:
        """Generate Forma-Pipe 3D geometry via GBNF and strictly verify via forma-3d."""
        bridge = FormaBridge()
        grammar = load_forma_gbnf()
        feedback = ""
        last_code = ""
        last_res = FormaResult(False, False, -1, -1, "", "not run")

        sys_msg = (
            "Output ONLY valid Forma-Pipe 3D DSL (unit mm). "
            "Prims: box(w, d, h), cyl(r, h), cone(r1, r2, h), sphere(r), torus(R, r). "
            "Ops: cut(...), sub(...), add(...), bevel(...), shell(...), move(x, y, z), rot(rx, ry, rz). "
            "Example: cyl(r=20, h=8) | cut(cyl(r=6, h=10) | move(z=-1))"
        )
        for _attempt in range(max_repairs + 1):
            user_msg = f"Design: {description}"
            if feedback:
                user_msg += f"\nPrevious script:\n{last_code}\nFix compiler error:\n{feedback}"
            code = self.chat(
                [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
                max_tokens=96,
                temperature=0.15,
                grammar=grammar,
                enable_thinking=False,
                stop=["\n\n"],
            )
            # Strip accidental markdown fence if any slipped in
            code = re.sub(r"^```[a-zA-Z]*\n?|```$", "", code.strip()).strip()
            last_code = code
            last_res = bridge.eval_strict(code, out_path=out_path, render_path=render_path)
            if last_res.ok and last_res.watertight and last_res.non_manifold == 0:
                return last_code, last_res
            feedback = last_res.stderr or last_res.stdout or "Geometry not watertight."

        return last_code, last_res
