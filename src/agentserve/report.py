"""Turn the raw files in `results/` into tables. No number is typed by hand."""

import json
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from agentserve.config import POLICIES
from agentserve.experiments import MEMORY, TRAFFIC, Row, read_rows
from agentserve.metrics import interval

Pick = Callable[[Row], float]

# Every table says which model and which clock its numbers come from.
SIMULATED = "Simulated clock, fake model. Counts are exact; milliseconds are simulated."
SOURCES = {
    "replay": "Simulated clock, fake model, prompt lengths from recorded scripted agents.",
    "real": "Real 3.4M model, simulated clock. One traffic seed.",
    "exact": "Real 3.4M model, except for the last table, which uses no model.",
    "live": "Real 3.4M model, real time over HTTP. One run per policy, one after the other.",
}


def table(head: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows])


def spread(rows: Sequence[Row], pick: Pick, digits: int = 0, scale: float = 1.0) -> str:
    """Mean and 95% interval over seeds."""
    mean, low, high = (x * scale for x in interval([pick(row) for row in rows]))
    return f"{mean:,.{digits}f} ({low:,.{digits}f} to {high:,.{digits}f})"


def wait(kind: str, key: str) -> Pick:
    return lambda row: float(row["waits"][kind][key])


def load(results: Path, name: str) -> Any:
    return json.loads((results / name).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- tables


def policy_table(rows: Sequence[Row], traffic: str, memory: str) -> str:
    kinds = {"agents": ["agent"], "chat": ["chat"], "mixed": ["agent", "chat"]}[traffic]
    head = ["Policy", "Prompt tokens computed", "Cache hits (%)", "Passes"]
    head += [f"First token, slowest 5% of {kind} requests (simulated ms)" for kind in kinds]
    body = []
    for name in POLICIES:
        group = [
            r
            for r in rows
            if r["traffic"] == traffic and r["memory"] == memory and r["policy"] == name
        ]
        if not group:
            continue
        cells = [name, spread(group, lambda r: r["prompt_computed"] + r["recomputed"])]
        cells += [spread(group, lambda r: r["hit_rate"], 0, 100)]
        cells += [spread(group, lambda r: r["passes"])]
        cells += [spread(group, wait(kind, "ttft_ms_p95"), 1) for kind in kinds]
        body.append(cells)
    return table(head, body)


def memory_table(rows: Sequence[Row]) -> str:
    """How much cache is used while requests run, and how much waits for paused agents."""
    body = []
    for memory in MEMORY:
        for name in ("continuous", "prefix reuse", "hold", "soft hold"):
            group = [
                r
                for r in rows
                if r["traffic"] == "mixed" and r["memory"] == memory and r["policy"] == name
            ]
            scale = 100 / MEMORY[memory]
            body.append(
                [
                    f"{memory} ({MEMORY[memory]} blocks)",
                    name,
                    spread(group, lambda r: r["peak_running_blocks"], 0, scale),
                    spread(group, lambda r: r["mean_running_blocks"], 1, scale),
                    spread(group, lambda r: r["mean_held_blocks"], 1, scale),
                    spread(group, lambda r: r["mean_idle_blocks"], 1, scale),
                    spread(group, lambda r: r["preemptions"], 1),
                ]
            )
    head = ["Memory", "Policy", "Running, peak %", "Running, mean %", "Held, mean %"]
    return table([*head, "Old cache, mean %", "Preemptions"], body)


def saving_table(rows: Sequence[Row]) -> str:
    """Prompt tokens saved against the policy one step simpler, seed by seed."""
    body = []
    for traffic in TRAFFIC:
        for memory in MEMORY:
            cells = [traffic, memory]
            for name, before in (("prefix reuse", "continuous"), ("soft hold", "prefix reuse")):
                pairs = _paired(rows, traffic, memory, name, before)
                cells.append(_share(pairs) if pairs else "same by design")
            body.append(cells)
    head = ["Traffic", "Memory", "Prefix reuse saves", "Soft hold saves on top"]
    return table(head, body)


def _paired(
    rows: Sequence[Row], traffic: str, memory: str, name: str, before: str
) -> list[tuple[float, float]]:
    found: dict[int, dict[str, float]] = {}
    for row in rows:
        if row["traffic"] == traffic and row["memory"] == memory:
            total = row["prompt_computed"] + row["recomputed"]
            found.setdefault(row["seed"], {})[row["policy"]] = total
    return [(cell[name], cell[before]) for cell in found.values() if name in cell]


def _share(pairs: Sequence[tuple[float, float]]) -> str:
    mean, low, high = interval([100 * (1 - after / before) for after, before in pairs])
    return f"{mean:.0f}% ({low:.0f} to {high:.0f})"


def hold_table(rows: Sequence[Row]) -> str:
    body = []
    for memory in ("tight", "medium"):
        for hold_ms in sorted({row["hold_ms"] for row in rows}):
            cells = [memory, f"{hold_ms / 1000:g} s"]
            for name in ("hold", "soft hold"):
                group = [
                    r
                    for r in rows
                    if (r["memory"], r["policy"], r["hold_ms"]) == (memory, name, hold_ms)
                ]
                cells.append(spread(group, lambda r: r["prompt_computed"] + r["recomputed"]))
                cells.append(spread(group, wait("chat", "ttft_ms_p95"), 1))
            body.append(cells)
    head = [
        "Memory",
        "Hold time",
        "Hard: tokens computed",
        "Hard: slowest 5% of chat (simulated ms)",
    ]
    return table([*head, "Soft: tokens computed", "Soft: slowest 5% of chat (simulated ms)"], body)


def block_table(rows: Sequence[Row]) -> str:
    body = []
    for traffic in ("agents", "chat"):
        for size in (4, 8, 16, 32):
            group = [r for r in rows if r["traffic"] == traffic and r["block_size"] == size]
            hits = spread(group, lambda r: r["hit_rate"], 1, 100)
            body.append([traffic, str(size), hits, spread(group, lambda r: r["prompt_computed"])])
    return table(["Traffic", "Tokens per block", "Cache hits (%)", "Prompt tokens computed"], body)


def fan_out_table(rows: Sequence[Row]) -> str:
    body = []
    for count in (2, 4, 6):
        for waits in (True, False):
            group = [r for r in rows if r["subagents"] == count and r["wait"] == waits]
            body.append(
                [
                    str(count),
                    "yes" if waits else "no",
                    spread(group, lambda r: r["prompt_computed"]),
                    spread(group, wait("agent", "ttft_ms_median"), 1),
                    spread(group, wait("agent", "ttft_ms_p95"), 1),
                ]
            )
    head = ["Subagents", "Wait for the shared prefix", "Prompt tokens computed"]
    return table([*head, "First token, median (simulated ms)", "Slowest 5% (simulated ms)"], body)


def replay_table(data: Row) -> str:
    body = [
        [
            row["memory"],
            row["policy"],
            f"{row['prompt_computed'] + row['recomputed']:,}",
            f"{100 * row['hit_rate']:.0f}%",
            f"{row['passes']:,}",
            f"{row['all_waits']['work_median']:,}",
        ]
        for row in data["rows"]
    ]
    head = ["Memory", "Policy", "Prompt tokens computed", "Cache hits", "Passes"]
    return table([*head, "Tokens computed before a first token, median"], body)


def real_table(data: Row) -> str:
    body = []
    for row in data["rows"]:
        checked = "replies_equal_to_plain" in row
        equal = (
            f"{row['replies_equal_to_plain']} of {row['requests']}" if checked else "not checked"
        )
        same = ("yes" if row["same_counts_on_fake"] else "no") if checked else "not checked"
        body.append(
            [
                row["traffic"],
                row["policy"],
                equal,
                same,
                f"{row['prompt_computed'] + row['recomputed']:,}",
                f"{100 * row['hit_rate']:.0f}%",
                f"{row['passes']:,}",
                str(row["preemptions"]),
            ]
        )
    head = ["Traffic", "Policy", "Replies equal to plain decoding", "Same counts on the fake model"]
    return table([*head, "Prompt tokens computed", "Cache hits", "Passes", "Preemptions"], body)


def exactness_tables(data: Row, shapes: Row) -> str:
    single, double = data["logits"]
    body = [
        [
            way,
            f"{single['bit_identical'][way]} of {single['prompts']}",
            f"{single['largest_difference'][way]:.1e}",
            f"{double['bit_identical'][way]} of {double['prompts']}",
            f"{double['largest_difference'][way]:.1e}",
        ]
        for way in single["largest_difference"]
    ]
    head = ["Same prompt, computed another way", "Bit-identical, float32", "Largest gap"]
    logits = table([*head, "Bit-identical, float64", "Largest gap "], body)
    rows = [
        [name, f"{r['requests_equal']} of {r['requests']}", str(r["tokens"]), str(r["preemptions"])]
        for name, r in data["tokens"]["float32"].items()
    ]
    tokens = table(["Policy", "Replies equal to plain decoding", "Tokens", "Preemptions"], rows)
    counts = ["1", "2", "3", "4", "5", "8", "16", "32"]
    products = [
        [f"{product}, {dtype}", *("same" if bits[n] else "differs" for n in counts)]
        for dtype, both in shapes["same_bits_when_n_rows_are_computed_alone"].items()
        for product, bits in both.items()
    ]
    shape = table(["Rows computed alone", *counts], products)
    margin = single["smallest_margin"]
    return (
        f"{logits}\n\nSmallest gap between the best and second-best token over the "
        f"{single['prompts']} prompts: {margin:.1e}.\n\n{tokens}\n\n"
        f"A plain matrix product with random numbers, no model:\n\n{shape}"
    )


def live_table(results: Path) -> str:
    body = []
    for name in ("continuous", "soft-hold"):
        data = load(results, f"live/{name}.json")
        stats = data["stats"]
        seconds = sorted(row["seconds"] for row in data["requests"])
        body.append(
            [
                data["policy"],
                f"{len(seconds)}",
                f"{len(data['failed'])}",
                f"{stats['prompt_computed'] + stats['recomputed']:,}",
                f"{100 * stats['cached_tokens'] / stats['prompt_tokens']:.0f}%",
                f"{stats['passes']:,}",
                f"{1000 * seconds[len(seconds) // 2]:.0f}",
                f"{1000 * seconds[int(0.95 * len(seconds))]:.0f}",
                " / ".join(str(x) for x in data["measured_on"]["load_average"]),
            ]
        )
    head = ["Policy", "Requests", "Failed", "Prompt tokens computed", "Cache hits", "Passes"]
    head += ["Whole request, median (ms)", "Slowest 5% (ms)", "Load average"]
    return table(head, body)


# ---------------------------------------------------------------------------- files


def blocks(results: Path) -> dict[str, str]:
    """Every generated table by name. The README uses some, RESULTS.md uses all."""
    policies = read_rows(results / "policies.jsonl")
    made = {
        f"{traffic}-{memory}": policy_table(policies, traffic, memory)
        for traffic in TRAFFIC
        for memory in MEMORY
    }
    made |= {
        "saving": saving_table(policies),
        "memory": memory_table(policies),
        "hold": hold_table(read_rows(results / "hold.jsonl")),
        "blocks": block_table(read_rows(results / "blocks.jsonl")),
        "fan-out": fan_out_table(read_rows(results / "fan_out.jsonl")),
        "replay": replay_table(load(results, "replay.json")),
        "real": real_table(load(results, "real_model.json")),
        "exact": exactness_tables(
            load(results, "exactness.json"), load(results, "shape_effect.json")
        ),
        "live": live_table(results),
    }
    return {name: f"*{SOURCES.get(name, SIMULATED)}*\n\n{text}" for name, text in made.items()}


def results_page(results: Path) -> str:
    made = blocks(results)
    cost = load(results, "cost_model.json")
    parts = [
        "# Measured results",
        "Generated by `agent-serve report` from the raw files in this folder.",
        "Cells with brackets are means over simulated minutes, with a 95% bootstrap interval "
        "over seeds. Settings were chosen on seeds 0 to 4. The seeds here are 100 to 119 for "
        "the policies and 100 to 109 for the other sweeps.",
        "## Clock of the simulation",
        f"One pass costs {cost['per_pass_ms']} ms plus {cost['per_token_ms']} ms per token, "
        f"fitted to the fastest of {cost['repeats']} timings of {len(cost['rows'])} pass shapes "
        f"on the real model (R² {cost['r_squared']}). Load average during the run: "
        f"{' / '.join(str(x) for x in cost['measured_on']['load_average'])} on a shared laptop.",
    ]
    for traffic in TRAFFIC:
        for memory, count in MEMORY.items():
            parts += [
                f"## {traffic.capitalize()} traffic, {memory} memory ({count} blocks)",
                made[f"{traffic}-{memory}"],
            ]
    for key, title in (
        ("saving", "Prompt work saved"),
        ("memory", "Memory, mixed traffic (share of all blocks)"),
        ("hold", "How long to hold, mixed traffic"),
        ("blocks", "Block size, same memory in bytes"),
        ("fan-out", "Parallel subagents"),
        ("replay", "Recorded coding-agent runs at full length"),
        ("real", "The trained model on fifteen simulated seconds"),
        ("exact", "Exactness"),
        ("live", "One real minute over HTTP"),
    ):
        parts += [f"## {title}", made[key]]
    return "\n\n".join(parts) + "\n"


def write_results(results: Path) -> None:
    (results / "RESULTS.md").write_text(results_page(results), encoding="utf-8")


def fill(text: str, made: dict[str, str]) -> str:
    """Replace what stands between `<!-- table:name -->` and `<!-- end -->`."""

    def swap(match: re.Match[str]) -> str:
        return f"<!-- table:{match[1]} -->\n{made[match[1]]}\n<!-- end -->"

    return re.sub(r"<!-- table:([a-z-]+) -->\n.*?<!-- end -->", swap, text, flags=re.DOTALL)


def update_readme(results: Path, readme: Path) -> None:
    text = readme.read_text(encoding="utf-8")
    readme.write_text(fill(text, blocks(results)), encoding="utf-8")
