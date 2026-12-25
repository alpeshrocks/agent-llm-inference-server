"""Measure what a pass costs on this machine, for the simulated clock."""

import random
import statistics
import time
from typing import Any

import numpy as np

from agentserve.backends.base import Backend, Choice, Slice

BLOCK = 8


def calibrate(backend: Backend, repeats: int = 40) -> dict[str, Any]:
    """Time passes of many shapes and fit `per_pass + per_token * tokens`.

    Other programs share the machine and its load drifts. The shapes are therefore timed in
    a new random order on every round, and the fit uses the fastest time of each shape.
    """
    per_row = -(-backend.max_context // BLOCK)
    backend.prepare(per_row * 9, BLOCK)

    def part(row: int, start: int, count: int) -> Slice:
        blocks = range(row * per_row, row * per_row + -(-(start + count) // BLOCK))
        return Slice(tuple(range(1, count + 1)), start, tuple(blocks), Choice())

    shapes = [
        (context, replies, chunk)
        for context in (64, 120)
        for replies in (0, 1, 4, 8)
        for chunk in (0, 16, 64, 120)
        if replies or chunk
    ]
    times: dict[tuple[int, int, int], list[float]] = {shape: [] for shape in shapes}
    rng = random.Random(0)  # noqa: S311 - run order, not a secret
    for _ in range(repeats):
        for shape in rng.sample(shapes, len(shapes)):
            context, replies, chunk = shape
            batch = [part(row, context, 1) for row in range(replies)]
            if chunk:
                batch.append(part(8, context, chunk))
            start = time.perf_counter()
            backend.forward(batch)
            times[shape].append((time.perf_counter() - start) * 1000)
    rows = [
        {
            "context": context,
            "replies": replies,
            "chunk": chunk,
            "tokens": replies + chunk,
            "median_ms": round(statistics.median(values), 3),
            "fastest_ms": round(min(values), 3),
        }
        for (context, replies, chunk), values in times.items()
    ]
    tokens = np.array([row["tokens"] for row in rows], dtype=float)
    cost = np.array([row["fastest_ms"] for row in rows], dtype=float)
    design = np.stack([np.ones_like(tokens), tokens], axis=1)
    (per_pass, per_token), *_ = np.linalg.lstsq(design, cost, rcond=None)
    rest = cost - design @ np.array([per_pass, per_token])
    return {
        "per_pass_ms": round(float(per_pass), 3),
        "per_token_ms": round(float(per_token), 4),
        "r_squared": round(1 - float(rest @ rest) / float(((cost - cost.mean()) ** 2).sum()), 3),
        "repeats": repeats,
        "backend": backend.name,
        "rows": rows,
    }
