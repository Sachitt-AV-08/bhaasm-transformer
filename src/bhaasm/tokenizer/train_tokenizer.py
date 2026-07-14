from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]
_BOS = "<bos>"
_EOS = "<eos>"
_PAD = "<pad>"
_UNK = "<unk>"


class SimpleCharTokenizer:
    def __init__(self, vocab: dict[str, int] | None = None) -> None:
        self.vocab = vocab or {token: index for index, token in enumerate(SPECIAL_TOKENS)}
        self.inverse_vocab = {index: token for token, index in self.vocab.items()}

    @classmethod
    def train_from_texts(cls, texts: list[str]) -> "SimpleCharTokenizer":
        vocab = {token: index for index, token in enumerate(SPECIAL_TOKENS)}
        for char in sorted(set("".join(texts))):
            if char not in vocab:
                vocab[char] = len(vocab)
        return cls(vocab)

    @property
    def pad_id(self) -> int:
        return self.vocab[_PAD]

    @property
    def bos_id(self) -> int:
        return self.vocab[_BOS]

    @property
    def eos_id(self) -> int:
        return self.vocab[_EOS]

    @property
    def unk_id(self) -> int:
        return self.vocab[_UNK]

    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
        ids = [self.vocab.get(char, self.unk_id) for char in text]
        if add_special_tokens:
            return [self.bos_id, *ids, self.eos_id]
        return ids

    def decode(self, ids: list[int]) -> str:
        pieces: list[str] = []
        skip = set(SPECIAL_TOKENS)
        for token_id in ids:
            token = self.inverse_vocab.get(int(token_id), _UNK)
            if token not in skip:
                pieces.append(token)
        return "".join(pieces)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"vocab": self.vocab, "type": "char"}, indent=2, sort_keys=True), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "SimpleCharTokenizer":
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls({key: int(value) for key, value in data["vocab"].items()})


class HuggingFaceBPETokenizer:
    def __init__(self, path: str | Path | None = None) -> None:
        self._tokenizer: Any = None
        self._special_ids: dict[str, int] = {}
        if path is not None:
            self.load(path)

    @property
    def vocab(self) -> dict[str, int]:
        if self._tokenizer is None:
            return {}
        return dict(self._tokenizer.get_vocab())

    @property
    def pad_id(self) -> int:
        return self._special_ids.get(_PAD, 0)

    @property
    def bos_id(self) -> int:
        return self._special_ids.get(_BOS, 1)

    @property
    def eos_id(self) -> int:
        return self._special_ids.get(_EOS, 2)

    @property
    def unk_id(self) -> int:
        return self._special_ids.get(_UNK, 3)

    def train(self, texts: list[str], vocab_size: int = 32000) -> None:
        from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, processors

        self._tokenizer = Tokenizer(models.BPE(unk_token=_UNK))
        self._tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        self._tokenizer.decoder = decoders.ByteLevel()
        self._tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)

        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            special_tokens=SPECIAL_TOKENS,
            show_progress=True,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
        self._tokenizer.train_from_iterator(texts, trainer=trainer)

        self._tokenizer.add_special_tokens(SPECIAL_TOKENS)
        self._special_ids = {t: self._tokenizer.token_to_id(t) for t in SPECIAL_TOKENS}
        print(f"  Trained BPE vocab: {self._tokenizer.get_vocab_size()} tokens")

    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
        if self._tokenizer is None:
            return []
        result = self._tokenizer.encode(text)
        ids = result.ids
        if add_special_tokens:
            return [self.bos_id] + ids + [self.eos_id]
        return ids

    def decode(self, ids: list[int]) -> str:
        if self._tokenizer is None:
            return ""
        skip_ids = {self.pad_id, self.bos_id, self.eos_id, self.unk_id}
        filtered = [i for i in ids if i not in skip_ids]
        if not filtered:
            return ""
        return self._tokenizer.decode(filtered)

    def save(self, path_prefix: str | Path) -> None:
        from tokenizers import Tokenizer
        pp = Path(str(path_prefix))
        pp.parent.mkdir(parents=True, exist_ok=True)
        model_path = pp.with_suffix(".json")
        self._tokenizer.save(str(model_path))
        print(f"  Saved BPE tokenizer: {model_path}")

    def load(self, path_prefix: str | Path) -> None:
        from tokenizers import Tokenizer
        pp = Path(str(path_prefix))
        model_path = pp.with_suffix(".json") if not str(pp).endswith(".json") else pp
        if not model_path.exists():
            raise FileNotFoundError(f"Tokenizer file not found: {model_path}")
        self._tokenizer = Tokenizer.from_file(str(model_path))
        self._special_ids = {t: self._tokenizer.token_to_id(t) for t in SPECIAL_TOKENS}

    __class_getitem__ = classmethod(lambda cls, item: cls)


class BPETokenizer(HuggingFaceBPETokenizer):
    pass


def load_jsonl_texts(path: Path) -> list[str]:
    texts: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        texts.append(str(item.get("input", "")))
        texts.append(str(item.get("output", "")))
    return texts


def load_tokenizer(path: str | Path) -> SimpleCharTokenizer | BPETokenizer:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Tokenizer not found: {p}")
    raw = p.read_text(encoding="utf-8")
    try:
        data = json.loads(raw)
        if "model" in data and isinstance(data["model"], dict):
            t = BPETokenizer()
            t.load(p)
            return t
    except Exception:
        pass
    return SimpleCharTokenizer.load(p)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BHAASM tokenizer")
    parser.add_argument("--type", choices=["char", "bpe"], default="char")
    parser.add_argument("--vocab-size", type=int, default=32000)
    parser.add_argument("--out", default="data/bpe_tokenizer")
    parser.add_argument("--data", nargs="*", default=[], help="JSONL files for training")
    args = parser.parse_args()

    if args.type == "char":
        texts = []
        if args.data:
            for d in args.data:
                texts.extend(load_jsonl_texts(Path(d)))
        tokenizer = SimpleCharTokenizer.train_from_texts(texts or [" "])
        tokenizer.save(Path(args.out).with_suffix(".json"))
        print(f"saved char tokenizer: {args.out}.json  ({len(tokenizer.vocab)} tokens)")
        return

    print("Training BPE tokenizer...")
    texts = []
    if args.data:
        for d in args.data:
            texts.extend(load_jsonl_texts(Path(d)))
    if not texts:
        print("ERROR: no training texts found")
        sys.exit(1)

    tokenizer = BPETokenizer()
    tokenizer.train(texts, vocab_size=min(args.vocab_size, 40000))
    tokenizer.save(args.out)

    test_text = "BHAASM, start demo mode"
    ids = tokenizer.encode(test_text)
    decoded = tokenizer.decode(ids)
    print(f"  Encode test: '{test_text}' -> {len(ids)} ids")
    print(f"  Decode test: '{decoded}'")
    print(f"  Match: {test_text in decoded}")


if __name__ == "__main__":
    main()
