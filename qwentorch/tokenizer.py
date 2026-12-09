"""Standalone Byte-Level BPE tokenizer training, serialization, and ChatML formatting."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL_TOKENS: tuple[str, ...] = (
    "<|endoftext|>",
    "<|pad|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|image_pad|>",
    "<|video_pad|>",
)


class Qwen4Tokenizer:
    """Byte-Level BPE tokenizer wrapper backed by standalone `tokenizers`."""

    def __init__(self, backend: Tokenizer) -> None:
        self._backend = backend
        self.eos_token_id = self._require_token_id("<|endoftext|>")
        self.pad_token_id = self._require_token_id("<|pad|>")
        self.im_start_token_id = self._require_token_id("<|im_start|>")
        self.im_end_token_id = self._require_token_id("<|im_end|>")
        self.image_pad_token_id = self._require_token_id("<|image_pad|>")
        self.video_pad_token_id = self._require_token_id("<|video_pad|>")

    def _require_token_id(self, token: str) -> int:
        token_id = self._backend.token_to_id(token)
        if token_id is None:
            raise ValueError(f"Tokenizer is missing required special token {token!r}.")
        return int(token_id)

    @property
    def vocab_size(self) -> int:
        return int(self._backend.get_vocab_size(with_added_tokens=True))

    @classmethod
    def _new_untrained_bpe(cls, vocab_size: int, min_frequency: int) -> tuple[Tokenizer, trainers.BpeTrainer]:
        min_required = len(SPECIAL_TOKENS) + len(pre_tokenizers.ByteLevel.alphabet())
        if vocab_size < min_required:
            raise ValueError(f"Byte-level BPE vocab_size must be >= {min_required}, got {vocab_size}.")
        tokenizer = Tokenizer(models.BPE())
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=list(SPECIAL_TOKENS),
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        )
        return tokenizer, trainer

    @classmethod
    def train_from_files(
        cls,
        files: Sequence[Path],
        *,
        vocab_size: int = 2048,
        min_frequency: int = 2,
    ) -> Qwen4Tokenizer:
        if not files:
            raise ValueError("Cannot train Qwen4Tokenizer on an empty file list.")
        missing = [str(path) for path in files if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Tokenizer training file(s) not found: {', '.join(missing)}")
        tokenizer, trainer = cls._new_untrained_bpe(vocab_size=vocab_size, min_frequency=min_frequency)
        tokenizer.train([str(path) for path in files], trainer=trainer)
        return cls(tokenizer)

    @classmethod
    def train_from_texts(
        cls,
        texts: Iterable[str],
        *,
        vocab_size: int = 2048,
        min_frequency: int = 2,
    ) -> Qwen4Tokenizer:
        tokenizer, trainer = cls._new_untrained_bpe(vocab_size=vocab_size, min_frequency=min_frequency)
        tokenizer.train_from_iterator(texts, trainer=trainer)
        return cls(tokenizer)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._backend.save(str(path))

    @classmethod
    def load(cls, path: Path) -> Qwen4Tokenizer:
        if not path.is_file():
            raise FileNotFoundError(f"Tokenizer file does not exist: {path}")
        return cls(Tokenizer.from_file(str(path)))

    def encode(self, text: str, *, add_eos: bool = False) -> list[int]:
        encoded = list(self._backend.encode(text, add_special_tokens=False).ids)
        if add_eos:
            encoded.append(self.eos_token_id)
        return encoded

    def decode(self, token_ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
        return str(self._backend.decode(list(token_ids), skip_special_tokens=skip_special_tokens))

    def format_chat(
        self,
        messages: Sequence[tuple[str, str]],
        *,
        add_generation_prompt: bool = False,
    ) -> str:
        """Render (role, content) turns into Qwen ChatML text."""
        if not messages:
            raise ValueError("messages must contain at least one (role, content) turn.")
        parts = [f"<|im_start|>{role}\n{content}<|im_end|>\n" for role, content in messages]
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        return "".join(parts)
