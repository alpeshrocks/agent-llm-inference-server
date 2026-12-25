"""A request as the caller states it, and the job the engine keeps for it."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal

from agentserve.backends.base import Choice

FinishReason = Literal["stop", "length", "cancelled"]


GREEDY = Choice()


def never_returns(_: Sequence[int]) -> bool:
    return False


@dataclass(frozen=True)
class Request:
    """`returns` looks at the finished reply and says whether the caller will be back.

    An agent that has just emitted a tool call will send the same conversation again as
    soon as the tool is done. That is the one fact about agents the scheduler can use.
    """

    id: str
    prompt: tuple[int, ...]
    max_new_tokens: int
    choice: Choice = GREEDY
    stop_ids: frozenset[int] = frozenset()
    session: str | None = None
    returns: Callable[[Sequence[int]], bool] = never_returns


@dataclass(eq=False)
class Job:
    """A request in progress.

    `computed` counts the leading tokens whose keys and values are in `blocks`. Prompt
    processing, decoding and recovery after preemption are all the same step: compute
    some of `tokens[computed:]`.
    """

    request: Request
    arrived: float
    work_at_arrival: int
    tokens: list[int] = field(default_factory=list)
    blocks: list[int] = field(default_factory=list)
    computed: int = 0
    furthest: int = 0
    cached_tokens: int | None = None
    preemptions: int = 0
    first_token_at: float | None = None
    work_at_first_token: int | None = None
    finished_at: float | None = None
    finish_reason: FinishReason | None = None

    def __post_init__(self) -> None:
        self.tokens = list(self.request.prompt)

    @property
    def id(self) -> str:
        return self.request.id

    @property
    def prompt_length(self) -> int:
        return len(self.request.prompt)

    @property
    def output(self) -> list[int]:
        return self.tokens[self.prompt_length :]

    @property
    def remaining(self) -> int:
        return len(self.tokens) - self.computed

    @property
    def in_prompt(self) -> bool:
        return self.computed < self.prompt_length
