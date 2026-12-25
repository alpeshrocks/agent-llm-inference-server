"""The experiments behind the README. Each returns plain data for `results/`."""

import json
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

from agentserve.backends.base import Backend, Choice
from agentserve.backends.fake import FakeBackend
from agentserve.chat import ChatFormat
from agentserve.config import POLICIES, EngineConfig, policy
from agentserve.exactness import plain_reply
from agentserve.metrics import summarise
from agentserve.replay import sessions as sessions_from
from agentserve.replay import shared_system_tokens
from agentserve.simulate import CostModel, Outcome, Simulation
from agentserve.tokenizer import BPETokenizer
from agentserve.traffic import Session, TrafficConfig, count_requests, generate

# Settings were chosen by looking at seeds 0 to 4. Reported numbers use the seeds below.
DEV_SEEDS = tuple(range(5))
TEST_SEEDS = tuple(range(100, 120))
HOLD_MS = 4000.0
WORKERS = 3
MEMORY = {"tight": 96, "medium": 192, "ample": 768}
TRAFFIC = {
    "agents": TrafficConfig(agents_per_minute=120),
    "chat": TrafficConfig(agents_per_minute=0, chats_per_minute=120),
    "mixed": TrafficConfig(agents_per_minute=60, chats_per_minute=60),
}


def load_cost(results: Path) -> CostModel:
    data = json.loads((results / "cost_model.json").read_text(encoding="utf-8"))
    return CostModel(data["per_pass_ms"], data["per_token_ms"])


def new_chat() -> ChatFormat:
    return ChatFormat(BPETokenizer.load())


def play(
    backend: Backend,
    config: EngineConfig,
    cost: CostModel,
    chat: ChatFormat,
    sessions: Sequence[Session],
    resend_text: bool = False,
) -> tuple[Outcome, dict[str, Any]]:
    outcome = Simulation(backend, config, cost, chat, resend_text).run(sessions)
    return outcome, summarise(outcome)


def real_model(backend: Backend, cost: CostModel, seed: int = TEST_SEEDS[0]) -> dict[str, Any]:
    """Fifteen simulated seconds of traffic on the trained model, under every policy.

    Checks two things: every reply is equal to plain greedy decoding, and the fake back
    end gives the same counts, so that the larger sweeps can use it.
    """
    chat = new_chat()
    base = EngineConfig(num_blocks=MEMORY["tight"])
    rows = []
    for traffic in ("agents", "chat"):
        shape = TrafficConfig(
            minutes=0.25,
            agents_per_minute=TRAFFIC[traffic].agents_per_minute,
            chats_per_minute=TRAFFIC[traffic].chats_per_minute,
        )
        sessions = generate(shape, seed, chat)
        plain: dict[tuple[int, ...], list[int]] = {}
        for name in POLICIES:
            config = policy(name, base, HOLD_MS)
            outcome, summary = play(backend, config, cost, chat, sessions)
            equal = 0
            for job in outcome.jobs.values():
                prompt = job.request.prompt
                known = plain.get(prompt, [])
                if len(known) < len(job.output):
                    known = plain_reply(
                        backend, prompt, job.request.max_new_tokens, Choice(text_only=True)
                    )
                    plain[prompt] = known
                equal += job.output == known[: len(job.output)]
            _, fake = play(FakeBackend(), config, cost, chat, sessions)
            rows.append(
                {
                    "traffic": traffic,
                    "policy": name,
                    "replies_equal_to_plain": equal,
                    "same_counts_on_fake": summary == fake,
                    **summary,
                }
            )
        # Encoding a reply again can make it longer, so these two runs leave some headroom.
        sessions = generate(shape, seed, chat, max_context=224)
        config = policy("prefix reuse", EngineConfig(num_blocks=MEMORY["ample"]), HOLD_MS)
        for resend in (False, True):
            _, summary = play(backend, config, cost, chat, sessions, resend_text=resend)
            label = "text sent back" if resend else "tokens sent back"
            rows.append({"traffic": traffic, "policy": f"prefix reuse, {label}", **summary})
    return {
        "backend": backend.name,
        "seed": seed,
        "requests": {name: count_requests(generate(TRAFFIC[name], seed, chat)) for name in TRAFFIC},
        "blocks": MEMORY["tight"],
        "bytes_per_block": backend.bytes_per_block(),
        "rows": rows,
    }


# --------------------------------------------------------------------------- sweeps

Row = dict[str, Any]


def policy_cells() -> list[Row]:
    """Traffic, memory, policy and seed of the main comparison.

    Chat never pauses for a tool, so the two hold policies would repeat `prefix reuse`.
    """
    return [
        {"sweep": "policies", "traffic": traffic, "memory": memory, "policy": name, "seed": seed}
        for seed in TEST_SEEDS
        for traffic in TRAFFIC
        for memory in MEMORY
        for name in POLICIES
        if traffic != "chat" or "hold" not in name
    ]


def hold_cells() -> list[Row]:
    return [
        {"sweep": "hold", "memory": memory, "policy": name, "hold_ms": hold_ms, "seed": seed}
        for seed in TEST_SEEDS[:10]
        for memory in ("tight", "medium")
        for name in ("hold", "soft hold")
        for hold_ms in (250, 500, 1000, 2000, 4000, 8000, 16000)
    ]


def block_cells() -> list[Row]:
    return [
        {"sweep": "blocks", "traffic": traffic, "block_size": size, "seed": seed}
        for seed in TEST_SEEDS[:10]
        for traffic in ("agents", "chat")
        for size in (4, 8, 16, 32)
    ]


def fan_out_cells() -> list[Row]:
    return [
        {"sweep": "fan-out", "subagents": count, "wait": wait, "seed": seed}
        for seed in TEST_SEEDS[:10]
        for count in (2, 4, 6)
        for wait in (True, False)
    ]


def run_cell(cell: Row, cost: CostModel, chat: ChatFormat) -> Row:
    """One simulated minute on the fake back end."""
    shape = TRAFFIC[cell.get("traffic", "mixed")]
    base = EngineConfig(num_blocks=MEMORY[cell.get("memory", "ample")])
    match cell["sweep"]:
        case "policies" | "hold":
            config = policy(cell["policy"], base, cell.get("hold_ms", HOLD_MS))
        case "blocks":
            # The same amount of memory, cut into larger or smaller pieces.
            size = cell["block_size"]
            blocks = MEMORY["medium"] * base.block_size // size
            config = replace(base, block_size=size, num_blocks=blocks)
        case "fan-out":
            shape = replace(TRAFFIC["agents"], fan_out=1.0, subagents=cell["subagents"])
            config = replace(base, wait_for_shared_prefix=cell["wait"])
        case other:
            raise ValueError(f"unknown sweep {other!r}")
    sessions = generate(shape, cell["seed"], chat)
    return {**cell, **play(FakeBackend(), config, cost, chat, sessions)[1]}


def run_sweep(cells: Sequence[Row], path: Path, cost: CostModel) -> int:
    """Append one row per cell, in order. Cells that are already in the file are skipped."""
    done = set()
    if path.exists():
        for row in read_rows(path):
            done.add(json.dumps({key: row[key] for key in cells[0]}))
    todo = [cell for cell in cells if json.dumps(cell) not in done]
    with path.open("a", encoding="utf-8") as file, ProcessPoolExecutor(WORKERS) as pool:
        for row in pool.map(partial(run_cell, cost=cost, chat=new_chat()), todo, chunksize=8):
            file.write(json.dumps(row) + "\n")
            file.flush()
    return len(todo)


def read_rows(path: Path) -> list[Row]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


REPLAY_MEMORY = {"5 conversations": 960, "room for all": 16_384}


def run_replay(runs: Sequence[dict[str, Any]], cost: CostModel) -> dict[str, Any]:
    """Recorded coding-agent runs at full length, one starting every quarter second."""
    chat = new_chat()
    script = sessions_from(runs, chat, gap_ms=250.0)
    rows = []
    for memory, blocks in REPLAY_MEMORY.items():
        base = EngineConfig(num_blocks=blocks, block_size=16, max_pass_tokens=512)
        for name in POLICIES:
            config = policy(name, base, HOLD_MS)
            _, summary = play(FakeBackend(max_context=4096), config, cost, chat, script)
            rows.append({"memory": memory, "blocks": blocks, "policy": name, **summary})
    recorded = sum(call["prompt"] for run in runs for call in run["calls"])
    return {
        "runs": len(runs),
        "requests": count_requests(script),
        "recorded_prompt_tokens": int(recorded),
        "shared_system_tokens_assumed": shared_system_tokens(runs),
        "gap_ms": 250,
        "rows": rows,
    }
