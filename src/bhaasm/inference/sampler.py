from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import torch
from torch.nn import functional as F

from bhaasm.model.kv_cache import KVCache
from bhaasm.model.transformer import CodaTransformer
from bhaasm.tokenizer.train_tokenizer import load_tokenizer


@lru_cache(maxsize=1)
def _get_tokenizer(tokenizer_path: str = "data/bpe_tokenizer.json"):
    """Load and cache the BPE tokenizer (loaded once, reused across all calls)."""
    tok_path = Path(tokenizer_path)
    if tok_path.exists():
        return load_tokenizer(str(tok_path))
    return None


@torch.no_grad()
def generate_text(
    model: CodaTransformer,
    prompt: str,
    max_new_tokens: int = 256,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 0.95,
    eos_token_id: int | None = None,
    pad_token_id: int = 0,
) -> str:
    model.eval()
    device = next(model.parameters()).device

    tokens = _tokenize(prompt, model.config.vocab_size)
    input_ids = torch.tensor([tokens], dtype=torch.long, device=device)

    if input_ids.size(1) + max_new_tokens > model.config.block_size:
        max_new_tokens = model.config.block_size - input_ids.size(1)

    kv_cache = KVCache.empty(model.config.n_layer)

    for _ in range(max_new_tokens):
        if input_ids.size(1) > model.config.block_size:
            input_ids = input_ids[:, -model.config.block_size:]

        logits = model(input_ids, kv_cache=kv_cache, start_pos=input_ids.size(1) - 1 if _ > 0 else 0)
        next_logits = logits[:, -1, :] / max(temperature, 1e-8)

        if top_k > 0:
            top_k_vals, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
            threshold = top_k_vals[:, -1].unsqueeze(-1)
            next_logits[next_logits < threshold] = float("-inf")

        if top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(next_logits, descending=True)
            cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            sorted_indices_to_remove = cumulative_probs > top_p
            sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
            sorted_indices_to_remove[:, 0] = False
            indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
            next_logits[indices_to_remove] = float("-inf")

        probs = F.softmax(next_logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)

        input_ids = torch.cat([input_ids, next_token], dim=1)

        if eos_token_id is not None and next_token.item() == eos_token_id:
            break

    return _detokenize(input_ids[0].tolist())


def _tokenize(text: str, vocab_size: int) -> list[int]:
    """Tokenize text using cached BPE tokenizer, falling back to char-level."""
    tok = _get_tokenizer()
    if tok is not None:
        return tok.encode(text)
    return [min(ord(c), vocab_size - 1) for c in text] + [0]


def _detokenize(ids: list[int]) -> str:
    """Detokenize token IDs using cached BPE tokenizer, falling back to char-level."""
    tok = _get_tokenizer()
    if tok is not None:
        return tok.decode(ids)
    return "".join(chr(max(32, min(i, 0x10FFFF))) for i in ids if i > 0)


@torch.no_grad()
def sample_next_token(logits: torch.Tensor, temperature: float = 1.0, top_k: int = 0) -> torch.Tensor:
    logits = logits[:, -1, :] / max(temperature, 1e-8)
    if top_k > 0:
        vals, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        logits[logits < vals[:, -1:]] = float("-inf")
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)
