"""What the engine needs from a model.

The engine decides which tokens are computed in a pass and which blocks hold their keys
and values. The back end owns the tensors behind those blocks. To serve a larger local
model, implement these members; nothing else in the repository has to change. See
docs/ADDING_A_MODEL.md.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Choice:
    """How to pick the next token. Temperature 0 is greedy.

    `text_only` forbids control tokens, which keeps the length of a reply fixed in
    experiments. `seed` and the position together seed the draw, so a sampled reply does
    not depend on which other requests shared its batch.
    """

    temperature: float = 0.0
    seed: int = 0
    text_only: bool = False


@dataclass(frozen=True)
class Slice:
    """One request's share of a pass: `tokens` start at position `start`.

    `blocks` cover every position from 0 to the end of `tokens`. `choice` is None when
    the pass stops inside the prompt and no next token is wanted.
    """

    tokens: tuple[int, ...]
    start: int
    blocks: tuple[int, ...]
    choice: Choice | None

    @property
    def end(self) -> int:
        return self.start + len(self.tokens)


class Backend(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def max_context(self) -> int: ...

    def prepare(self, num_blocks: int, block_size: int) -> None:
        """Allocate storage for the key-value blocks. Called once by the engine."""

    def bytes_per_block(self) -> int:
        """Size of one block, for memory reports."""

    def forward(self, batch: Sequence[Slice]) -> list[int | None]:
        """Compute every slice, store its keys and values, and pick the next tokens."""

    def plain_next(self, tokens: Sequence[int], choice: Choice) -> int:
        """The next token computed from scratch: no cache, no batch, no blocks.

        This is the reference that every other path is tested against.
        """
