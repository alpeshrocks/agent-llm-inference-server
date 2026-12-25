"""Do batching, caching and paging change the numbers, and do they change the tokens?

Two measurements on the same model:

1. Logits. The last-token logits of one prompt are computed in several ways and compared
   with the plain forward pass, bit by bit.
2. Tokens. Whole requests run through the engine under pressure (small memory, mixed
   batches, preemption) and are compared with plain greedy decoding, one at a time.
"""

import random
from collections.abc import Sequence
from typing import Any

import torch

from agentserve.backends.base import Backend, Choice, Slice
from agentserve.backends.gpt import GPTBackend
from agentserve.config import POLICIES, EngineConfig, policy
from agentserve.engine import Engine
from agentserve.request import Request

BLOCK = 8


def plain_reply(backend: Backend, prompt: Sequence[int], count: int, choice: Choice) -> list[int]:
    """The reference: recompute the whole sequence for every new token."""
    tokens = list(prompt)
    for _ in range(count):
        tokens.append(backend.plain_next(tokens, choice))
    return tokens[len(prompt) :]


def logit_differences(backend: GPTBackend, prompts: Sequence[Sequence[int]]) -> dict[str, Any]:
    """Largest logit difference from the plain pass, per way of computing the same thing."""
    per_prompt = -(-backend.max_context // BLOCK)
    backend.prepare(per_prompt * 8, BLOCK)
    ways: dict[str, list[float]] = {
        "plain pass repeated": [],
        "through blocks, alone": [],
        "prefix cached, last token alone": [],
        "in a padded batch of 8": [],
        "prefix cached and batched": [],
    }
    margins: list[float] = []

    def part(row: int, tokens: Sequence[int], start: int, end: int) -> Slice:
        blocks = tuple(range(row * per_prompt, row * per_prompt + -(-end // BLOCK)))
        return Slice(tuple(tokens[start:end]), start, blocks, Choice())

    for first in range(0, len(prompts) - 7, 8):
        group = prompts[first : first + 8]
        plain = [backend.plain_logits(tokens)[-1] for tokens in group]
        for row, (tokens, want) in enumerate(zip(group, plain, strict=True)):
            top = want.topk(2).values
            margins.append(float(top[0] - top[1]))
            end = len(tokens)
            again = backend.plain_logits(tokens)[-1]
            alone = backend.paged_logits([part(row, tokens, 0, end)])[0]
            backend.paged_logits([part(row, tokens, 0, end - 1)])
            cached = backend.paged_logits([part(row, tokens, end - 1, end)])[0]
            for way, got in zip(list(ways)[:3], (again, alone, cached), strict=True):
                ways[way].append(float((got - want).abs().max()))
        whole = backend.paged_logits([part(r, t, 0, len(t)) for r, t in enumerate(group)])
        backend.paged_logits([part(r, t, 0, len(t) - 1) for r, t in enumerate(group)])
        last = backend.paged_logits([part(r, t, len(t) - 1, len(t)) for r, t in enumerate(group)])
        for row, want in enumerate(plain):
            ways["in a padded batch of 8"].append(float((whole[row] - want).abs().max()))
            ways["prefix cached and batched"].append(float((last[row] - want).abs().max()))
    margins.sort()
    return {
        "dtype": str(backend.dtype).removeprefix("torch."),
        "prompts": len(margins),
        "largest_difference": {way: max(values) for way, values in ways.items()},
        "bit_identical": {way: sum(v == 0 for v in values) for way, values in ways.items()},
        "smallest_margin": margins[0],
        "median_margin": margins[len(margins) // 2],
    }


def shape_effect(rows: Sequence[int] = (1, 2, 3, 4, 5, 8, 16, 32)) -> dict[str, Any]:
    """Compute the first n rows of a matrix product alone and compare the bits.

    This uses random matrices of the model's shapes and no model code. If the bits differ
    here, batching and caching cannot keep them equal either: a batch changes how many
    rows are multiplied together, and a cache leaves a single row.
    """
    rng = torch.Generator().manual_seed(0)
    report: dict[str, Any] = {}
    for dtype in (torch.float32, torch.float64):
        hidden = torch.randn(250, 192, generator=rng, dtype=dtype)
        # Both right-hand sides are transposed views, as in the model. The layout matters too.
        table = torch.randn(4096, 192, generator=rng, dtype=dtype).T
        queries = torch.randn(6, 250, 32, generator=rng, dtype=dtype)
        keys = torch.randn(6, 250, 32, generator=rng, dtype=dtype).transpose(-2, -1)
        project, score = hidden @ table, queries @ keys
        report[str(dtype).removeprefix("torch.")] = {
            "output projection": {
                str(n): bool(torch.equal(hidden[:n] @ table, project[:n])) for n in rows
            },
            "attention scores": {
                str(n): bool(torch.equal(queries[:, :n] @ keys, score[:, :n])) for n in rows
            },
        }
    return {"rows_computed_together": 250, "same_bits_when_n_rows_are_computed_alone": report}


def mixed_requests(backend: Backend, vocab: int, count: int, seed: int) -> list[Request]:
    """Requests that share prefixes at random depths, with random lengths."""
    rng = random.Random(seed)  # noqa: S311 - synthetic data, not a secret
    context = backend.max_context
    stems = [[rng.randrange(vocab) for _ in range(rng.randint(8, context // 2))] for _ in range(5)]
    requests = []
    for index in range(count):
        stem = rng.choice(stems)
        tail = [rng.randrange(vocab) for _ in range(rng.randint(1, context // 4))]
        prompt = (*stem[: rng.randint(1, len(stem))], *tail)
        room = min(48, context - len(prompt))
        requests.append(Request(f"r{index}", prompt, rng.randint(1, room)))
    return requests


def token_agreement(backend: Backend, requests: Sequence[Request], blocks: int) -> dict[str, Any]:
    """Engine replies against plain replies for every policy."""
    want = {r.id: plain_reply(backend, r.prompt, r.max_new_tokens, r.choice) for r in requests}
    rows: dict[str, Any] = {}
    for name in POLICIES[:-1]:
        config = policy(name, EngineConfig(num_blocks=blocks, block_size=BLOCK), hold_ms=1e9)
        now = [0.0]
        engine = Engine(backend, config, lambda now=now: now[0])  # type: ignore[misc]
        jobs = [engine.submit(request) for request in requests]
        while engine.busy:
            engine.step()
        rows[name] = {
            "requests_equal": sum(job.output == want[job.id] for job in jobs),
            "requests": len(jobs),
            "tokens": sum(len(job.output) for job in jobs),
            "preemptions": engine.counters.preemptions,
            "cached_tokens": engine.counters.cached_tokens,
        }
    return rows


def measure(path_backend: GPTBackend, double: GPTBackend, seed: int = 7) -> dict[str, Any]:
    vocab = path_backend.first_special
    rng = random.Random(seed)  # noqa: S311 - synthetic data, not a secret
    prompts = [[rng.randrange(vocab) for _ in range(rng.randint(2, 250))] for _ in range(160)]
    torch.manual_seed(seed)
    return {
        "logits": [logit_differences(path_backend, prompts), logit_differences(double, prompts)],
        "tokens": {
            "float32": token_agreement(
                path_backend, mixed_requests(path_backend, vocab, 60, seed), blocks=40
            )
        },
    }
