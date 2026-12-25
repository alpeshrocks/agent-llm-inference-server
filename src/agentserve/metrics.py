"""Summaries of a run, and intervals over repeated runs."""

import random
from collections.abc import Sequence
from typing import Any

from agentserve.request import Job
from agentserve.simulate import Outcome


def quantile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def waits(jobs: Sequence[Job]) -> dict[str, float]:
    """Time to first token, and the tokens the engine computed in the meantime.

    The second number does not depend on the clock: it is the work, for this request and
    for others, that stood between a request and its first token.
    """
    times = [job.first_token_at - job.arrived for job in jobs if job.first_token_at is not None]
    work = [
        job.work_at_first_token - job.work_at_arrival
        for job in jobs
        if job.work_at_first_token is not None
    ]
    return {
        "requests": len(times),
        "ttft_ms_median": round(quantile(times, 0.5), 2),
        "ttft_ms_p95": round(quantile(times, 0.95), 2),
        "work_median": quantile(work, 0.5),
        "work_p95": quantile(work, 0.95),
    }


def summarise(outcome: Outcome) -> dict[str, Any]:
    c, m = outcome.counters, outcome.memory
    groups: dict[str, list[Job]] = {}
    for name, job in outcome.jobs.items():
        kind = "chat" if outcome.kinds[name] == "chat" else "agent"
        groups.setdefault(kind, []).append(job)
    return {
        "requests": len(outcome.jobs),
        "rejected": outcome.rejected,
        "prompt_tokens": c.prompt_tokens,
        "prompt_computed": c.prompt_computed,
        "recomputed": c.recomputed,
        "decoded": c.decoded,
        "hit_rate": round(c.cached_tokens / c.prompt_tokens, 4),
        "passes": c.passes,
        "preemptions": c.preemptions,
        "evicted_blocks": outcome.evicted,
        "holds": c.holds,
        "holds_used": c.holds_used,
        "holds_expired": c.holds_expired,
        "holds_broken": c.holds_broken,
        "waits": {kind: waits(jobs) for kind, jobs in groups.items()},
        "all_waits": waits(list(outcome.jobs.values())),
        "peak_running_blocks": m.peak_running,
        "peak_held_blocks": m.peak_held,
        "mean_running_blocks": round(m.running_area / m.time, 2),
        "mean_held_blocks": round(m.held_area / m.time, 2),
        "mean_idle_blocks": round(m.idle_area / m.time, 2),
        "duration_ms": round(outcome.duration_ms),
    }


def interval(values: Sequence[float], rounds: int = 2000, seed: int = 0) -> list[float]:
    """Mean with a 95% bootstrap interval over runs: `[mean, low, high]`."""
    rng = random.Random(seed)  # noqa: S311 - resampling, not a secret
    count = len(values)
    means = sorted(sum(rng.choices(values, k=count)) / count for _ in range(rounds))
    mean = sum(values) / count
    return [round(x, 4) for x in (mean, means[int(0.025 * rounds)], means[int(0.975 * rounds)])]
