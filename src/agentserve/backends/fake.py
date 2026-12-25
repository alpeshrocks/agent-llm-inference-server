"""A deterministic stand-in for a model, used to test the scheduler.

Its "keys and values" are the token ids themselves, written into the same blocks a real
model would use. The next token is a checksum of everything read back through the block
table. If the engine ever hands over a wrong, stale or overwritten block, the output
changes, so equal tokens mean the bookkeeping was right.
"""

import zlib
from collections.abc import Sequence

import numpy as np

from agentserve.backends.base import Choice, Slice


class FakeBackend:
    def __init__(self, max_context: int = 256, vocab_size: int = 4096, special: int = 8) -> None:
        self.name = "fake"
        self.max_context = max_context
        self.vocab_size = vocab_size
        self.first_special = vocab_size - special
        self._block_size = 0
        self._pages = np.empty((0, 0), dtype=np.int32)

    def prepare(self, num_blocks: int, block_size: int) -> None:
        self._block_size = block_size
        self._pages = np.full((num_blocks, block_size), -1, dtype=np.int32)

    def bytes_per_block(self) -> int:
        return int(self._pages.itemsize) * self._block_size

    def forward(self, batch: Sequence[Slice]) -> list[int | None]:
        written: set[tuple[int, int]] = set()
        for part in batch:
            for position, token in enumerate(part.tokens, start=part.start):
                slot = (part.blocks[position // self._block_size], position % self._block_size)
                if slot in written:
                    raise RuntimeError("two requests wrote to the same cache slot in one pass")
                written.add(slot)
                self._pages[slot] = token
        return [self._next(part) for part in batch]

    def _next(self, part: Slice) -> int | None:
        if part.choice is None:
            return None
        seen = self._pages[list(part.blocks)].reshape(-1)[: part.end]
        return self._pick(seen, part.choice)

    def plain_next(self, tokens: Sequence[int], choice: Choice) -> int:
        return self._pick(np.asarray(tokens, dtype=np.int32), choice)

    def _pick(self, seen: "np.ndarray[tuple[int, ...], np.dtype[np.int32]]", choice: Choice) -> int:
        salt = choice.seed if choice.temperature > 0 else 0
        limit = self.first_special if choice.text_only else self.vocab_size
        return zlib.crc32(np.ascontiguousarray(seen).tobytes(), salt) % limit
