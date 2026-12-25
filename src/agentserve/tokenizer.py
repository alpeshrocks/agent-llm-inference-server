"""Byte-level byte-pair-encoding tokenizer.

Copied from gpt-from-scratch-toolcalling (same author, MIT) without the training code.
The merges in `assets/tokenizer.json` were learned there from a TinyStories slice and
synthetic tool calls. Any Unicode text round-trips, because every byte is a token.
"""

import json
import re
from collections.abc import Iterable, Sequence
from itertools import pairwise
from pathlib import Path

# The five alternatives partition every character: letters (anything in \w that is
# not a digit or underscore), single digits, underscores, other symbols, whitespace.
# Digits are single-character chunks on purpose, so numbers are always spelled
# digit by digit; that makes copying integers into tool calls a uniform task.
CHUNK_PATTERN = r" ?[^\W\d_]+| ?\d| ?_+| ?[^\s\w]+|\s+"

DEFAULT_SPECIAL_TOKENS: tuple[str, ...] = (
    "<|endoftext|>",
    "<|pad|>",
    "<|tools|>",
    "<|user|>",
    "<|call|>",
    "<|result|>",
    "<|answer|>",
    "<|end|>",
)

BUNDLED = Path(__file__).parent / "assets" / "tokenizer.json"
_FORMAT_VERSION = 1
_CACHE_LIMIT = 50_000

Pair = tuple[int, int]


class BPETokenizer:
    """Encode and decode text with a fixed list of merges and special tokens."""

    def __init__(
        self,
        merges: Sequence[Pair],
        special_tokens: Sequence[str] = DEFAULT_SPECIAL_TOKENS,
    ) -> None:
        if len(set(special_tokens)) != len(special_tokens):
            raise ValueError("special tokens must be unique")
        if any(not token for token in special_tokens):
            raise ValueError("special tokens must be non-empty strings")
        self.merges: list[Pair] = [(int(a), int(b)) for a, b in merges]
        self.special_tokens: list[str] = list(special_tokens)
        self._ranks: dict[Pair, int] = {pair: i for i, pair in enumerate(self.merges)}
        self._token_bytes: list[bytes] = [bytes([i]) for i in range(256)]
        for a, b in self.merges:
            limit = len(self._token_bytes)
            if not (0 <= a < limit and 0 <= b < limit):
                raise ValueError(f"merge ({a}, {b}) refers to a token that does not exist yet")
            self._token_bytes.append(self._token_bytes[a] + self._token_bytes[b])
        self._special_base = len(self._token_bytes)
        self._special_ids: dict[str, int] = {
            token: self._special_base + i for i, token in enumerate(self.special_tokens)
        }
        self._chunk_re = re.compile(CHUNK_PATTERN)
        self._special_re = (
            re.compile("|".join(re.escape(t) for t in sorted(self.special_tokens, key=len)[::-1]))
            if self.special_tokens
            else None
        )
        self._cache: dict[str, list[int]] = {}

    # ------------------------------------------------------------------ encoding

    def __len__(self) -> int:
        return self._special_base + len(self.special_tokens)

    @property
    def vocab_size(self) -> int:
        return len(self)

    def special_id(self, token: str) -> int:
        return self._special_ids[token]

    def is_special(self, token_id: int) -> bool:
        return token_id >= self._special_base

    def token_bytes(self, token_id: int) -> bytes:
        """Bytes of an ordinary token; special tokens render as their UTF-8 name."""
        if token_id < self._special_base:
            return self._token_bytes[token_id]
        return self.special_tokens[token_id - self._special_base].encode("utf-8")

    def ordinary_token_bytes(self) -> list[bytes]:
        """Byte strings of all non-special tokens, indexed by token id."""
        return list(self._token_bytes)

    def encode(self, text: str, allow_special: bool = False) -> list[int]:
        """Encode text to token ids.

        Special-token strings are only recognised when `allow_special` is true.
        Untrusted text (a user message, a tool result) must be encoded with the
        default so that it cannot inject control tokens into the prompt.
        """
        if not allow_special or self._special_re is None:
            return self._encode_ordinary(text)
        ids: list[int] = []
        position = 0
        for match in self._special_re.finditer(text):
            ids.extend(self._encode_ordinary(text[position : match.start()]))
            ids.append(self._special_ids[match.group()])
            position = match.end()
        ids.extend(self._encode_ordinary(text[position:]))
        return ids

    def _encode_ordinary(self, text: str) -> list[int]:
        ids: list[int] = []
        for chunk in self._chunk_re.findall(text):
            cached = self._cache.get(chunk)
            if cached is None:
                cached = self._encode_chunk(chunk.encode("utf-8"))
                if len(self._cache) >= _CACHE_LIMIT:
                    self._cache.clear()
                self._cache[chunk] = cached
            ids.extend(cached)
        return ids

    def _encode_chunk(self, data: bytes) -> list[int]:
        ids = list(data)
        while len(ids) > 1:
            best_rank = len(self.merges)
            best_pair: Pair | None = None
            for pair in pairwise(ids):
                rank = self._ranks.get(pair)
                if rank is not None and rank < best_rank:
                    best_rank, best_pair = rank, pair
            if best_pair is None:
                break
            ids = _merge_pair(ids, best_pair, 256 + best_rank)
        return ids

    def decode(self, ids: Iterable[int], skip_special: bool = False) -> str:
        """Decode token ids; invalid UTF-8 (a truncated character) becomes U+FFFD."""
        return self.decode_bytes(ids, skip_special).decode("utf-8", errors="replace")

    def decode_bytes(self, ids: Iterable[int], skip_special: bool = False) -> bytes:
        parts: list[bytes] = []
        for token_id in ids:
            if not 0 <= token_id < len(self):
                raise ValueError(f"token id {token_id} is outside the vocabulary")
            if token_id >= self._special_base:
                if not skip_special:
                    parts.append(self.token_bytes(token_id))
            else:
                parts.append(self._token_bytes[token_id])
        return b"".join(parts)

    # --------------------------------------------------------------- persistence

    @classmethod
    def load(cls, path: Path = BUNDLED) -> "BPETokenizer":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("version") != _FORMAT_VERSION:
            raise ValueError(f"unsupported tokenizer file version: {payload.get('version')!r}")
        if payload.get("chunk_pattern") != CHUNK_PATTERN:
            raise ValueError("tokenizer file was trained with a different chunk pattern")
        merges = [(int(a), int(b)) for a, b in payload["merges"]]
        return cls(merges, list(payload["special_tokens"]))


def _merge_pair(ids: list[int], pair: Pair, new_id: int) -> list[int]:
    merged: list[int] = []
    i = 0
    n = len(ids)
    while i < n:
        if i + 1 < n and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            merged.append(new_id)
            i += 2
        else:
            merged.append(ids[i])
            i += 1
    return merged
