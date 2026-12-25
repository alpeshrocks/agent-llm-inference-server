"""Engine settings and the five serving policies that the experiments compare."""

from dataclasses import dataclass, replace
from typing import Literal

Batching = Literal["single", "static", "continuous"]
HoldMode = Literal["hard", "soft"]


@dataclass(frozen=True)
class EngineConfig:
    """`hold_ms` is how long an agent's cache is kept while its tool runs; 0 turns it off.

    A hard hold makes newcomers wait for the held blocks. A soft hold only protects them
    from ordinary eviction: it is given up as soon as a waiting request needs the memory.
    """

    num_blocks: int = 256
    block_size: int = 8
    max_batch: int = 8
    max_pass_tokens: int = 128
    max_waiting: int = 1024
    batching: Batching = "continuous"
    prefix_reuse: bool = True
    wait_for_shared_prefix: bool = True
    hold_ms: float = 0.0
    hold_mode: HoldMode = "hard"

    def __post_init__(self) -> None:
        if self.max_batch < 1 or self.max_pass_tokens < 1 or self.max_waiting < 1:
            raise ValueError("batch, pass and queue limits must be positive")
        if self.hold_ms > 0 and not self.prefix_reuse:
            raise ValueError("holding a cache needs prefix reuse")


POLICIES = ("one at a time", "static batches", "continuous", "prefix reuse", "hold", "soft hold")


def policy(name: str, base: EngineConfig, hold_ms: float) -> EngineConfig:
    """Each policy adds one idea to the one before it; `soft hold` is a variant of `hold`."""
    plain = replace(base, prefix_reuse=False, hold_ms=0.0)
    reuse = replace(base, batching="continuous", prefix_reuse=True, hold_ms=0.0)
    match name:
        case "one at a time":
            return replace(plain, batching="single", max_batch=1)
        case "static batches":
            return replace(plain, batching="static")
        case "continuous":
            return replace(plain, batching="continuous")
        case "prefix reuse":
            return reuse
        case "hold":
            return replace(reuse, hold_ms=hold_ms, hold_mode="hard")
        case "soft hold":
            return replace(reuse, hold_ms=hold_ms, hold_mode="soft")
    raise ValueError(f"unknown policy {name!r}; choose one of {', '.join(POLICIES)}")
