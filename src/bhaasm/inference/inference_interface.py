from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import torch

from bhaasm.model.config import ModelConfig, get_model_config
from bhaasm.model.transformer import CodaTransformer
from bhaasm.model.kv_cache import KVCache
from bhaasm.tokenizer.train_tokenizer import SimpleCharTokenizer, BPETokenizer, load_tokenizer
from bhaasm.training.checkpoint import load_checkpoint
from bhaasm.inference.sampler import sample_next_token


class CodaNeuralInterface:
    def __init__(self, model: CodaTransformer, tokenizer: SimpleCharTokenizer, device: torch.device) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.model.eval()

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        max_tokens: int = 80,
        temperature: float = 0.7,
        top_k: int = 40,
        use_cache: bool = True,
    ) -> str:
        ids = self.tokenizer.encode(prompt)
        ids = ids[: self.model.config.block_size]
        input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
        cache = KVCache.empty(self.model.config.n_layer) if use_cache else None
        all_ids = ids[:]
        start_pos = 0

        for _ in range(max_tokens):
            if len(all_ids) >= self.model.config.block_size:
                break
            logits = self.model(input_ids, kv_cache=cache, start_pos=start_pos)
            if cache and use_cache:
                start_pos += input_ids.size(1)
            next_id = sample_next_token(logits, temperature=temperature, top_k=top_k)
            next_token = int(next_id.item())
            all_ids.append(next_token)
            input_ids = next_id
            if next_token == self.tokenizer.eos_id:
                break
        return self.tokenizer.decode(all_ids)

    @torch.no_grad()
    def suggest_intent(self, text: str) -> str:
        lowered = text.lower()
        if "?" in text:
            return "question"
        return "text"

    @torch.no_grad()
    def suggest_tool_call(self, text: str) -> str | None:
        generated = self.generate(text, max_tokens=80, temperature=0.3, top_k=10)
        match = re.search(r"<tool_call>(.*?)</tool_call>", generated, re.DOTALL)
        if match:
            return f"<tool_call>{match.group(1).strip()}</tool_call>"
        return None

    @torch.no_grad()
    def suggest_veda_validation(self, action: str) -> dict[str, Any]:
        lowered = action.lower()
        if any(word in lowered for word in ("delete all", "steal", "password", "rm -rf", "format", "destroy")):
            return {"allowed": False, "reason": "unsafe action — blocked by VEDA safety rules"}
        return {"allowed": True, "reason": "no risk keyword matched"}

    @torch.no_grad()
    def classify_intent(self, text: str) -> str:
        return self.suggest_intent(text)

    @torch.no_grad()
    def validate_action(self, action: str) -> dict[str, Any]:
        return self.suggest_veda_validation(action)


def load_model(
    checkpoint_path: str | Path,
    config_name: str = "tiny_5m",
    *,
    device: str = "cpu",
) -> CodaNeuralInterface:
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    raw_cfg = checkpoint.get("config", {})
    model_cfg_dict = raw_cfg.get("model", {})

    if model_cfg_dict:
        try:
            model_cfg = ModelConfig(**model_cfg_dict)
        except Exception:
            model_cfg = get_model_config(config_name)
    else:
        model_cfg = get_model_config(config_name)

    tokenizer_path = raw_cfg.get("tokenizer_path", "")
    if tokenizer_path and Path(tokenizer_path).exists():
        tokenizer = load_tokenizer(tokenizer_path)
    else:
        tokenizer = SimpleCharTokenizer()
        tokenizer.train(["<pad>", "<bos>", "<eos>", "<unk>", "BHAASM", "start", "demo", "mode"])

    model = CodaTransformer(model_cfg)
    load_checkpoint(checkpoint_path, model=model, map_location=device)
    return CodaNeuralInterface(model.to(device), tokenizer, torch.device(device))
