from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset, IterableDataset

from bhaasm.tokenizer.train_tokenizer import (
    SimpleCharTokenizer,
    BPETokenizer,
    load_jsonl_texts,
    load_tokenizer,
)


_PREFETCH_FACTOR = 2


class CodaJsonlDataset(Dataset):
    def __init__(self, path: Path | str, tokenizer: SimpleCharTokenizer | BPETokenizer, block_size: int) -> None:
        self.path = Path(path)
        self.tokenizer = tokenizer
        self.block_size = block_size
        cache_path = self.path.with_suffix(".pt")
        if cache_path.exists():
            self.examples = torch.load(cache_path, weights_only=True)
        else:
            self.examples = self._load_examples()
            torch.save(self.examples, cache_path)

    def _load_examples(self) -> list[torch.Tensor]:
        examples: list[torch.Tensor] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            text = f"<input>{item['input']}</input><output>{item['output']}</output>"
            ids = self.tokenizer.encode(text)
            if len(ids) < 2:
                continue
            ids = ids[: self.block_size + 1]
            pad_to = self.block_size + 1 - len(ids)
            if pad_to > 0:
                ids += [self.tokenizer.pad_id] * pad_to
            examples.append(torch.tensor(ids, dtype=torch.long))
        return examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        ids = self.examples[index]
        return ids[:-1], ids[1:]


class StreamingJsonlDataset(IterableDataset):
    def __init__(self, path: Path | str, tokenizer, block_size: int, shuffle_buffer: int = 1000):
        self.path = Path(path)
        self.tokenizer = tokenizer
        self.block_size = block_size
        self.shuffle_buffer = shuffle_buffer

    def __iter__(self):
        import random
        buffer = []
        for line in self.path.open(encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            text = f"<input>{item['input']}</input><output>{item['output']}</output>"
            ids = self.tokenizer.encode(text)
            if len(ids) < 2:
                continue
            ids = ids[: self.block_size + 1]
            pad_to = self.block_size + 1 - len(ids)
            if pad_to > 0:
                ids += [self.tokenizer.pad_id] * pad_to
            t = torch.tensor(ids, dtype=torch.long)
            buffer.append((t[:-1], t[1:]))
            if len(buffer) >= self.shuffle_buffer:
                random.shuffle(buffer)
                yield from buffer
                buffer = []
        if buffer:
            random.shuffle(buffer)
            yield from buffer


def load_or_train_tokenizer(dataset_path: Path, tokenizer_path: Path) -> SimpleCharTokenizer | BPETokenizer:
    if tokenizer_path.exists():
        return load_tokenizer(tokenizer_path)
    tokenizer = SimpleCharTokenizer.train_from_texts(load_jsonl_texts(dataset_path))
    tokenizer.save(tokenizer_path)
    return tokenizer


def create_dataloader(
    dataset_path: Path | str,
    tokenizer_path: Path | str,
    *,
    block_size: int,
    batch_size: int,
    shuffle: bool = True,
    streaming: bool = False,
) -> tuple[DataLoader, SimpleCharTokenizer | BPETokenizer]:
    dataset_path = Path(dataset_path)
    tokenizer_path = Path(tokenizer_path)
    tokenizer = load_or_train_tokenizer(dataset_path, tokenizer_path)

    if streaming:
        dataset = StreamingJsonlDataset(dataset_path, tokenizer, block_size)
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            num_workers=0,
            pin_memory=True,
        )
    else:
        dataset = CodaJsonlDataset(dataset_path, tokenizer, block_size)
        import os
        num_workers = min(2, os.cpu_count() or 1)
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=True,
            prefetch_factor=_PREFETCH_FACTOR if num_workers > 0 else None,
        )
    return loader, tokenizer
