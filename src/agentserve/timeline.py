"""Draw one minute of a server's log as a static HTML page."""

import gzip
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from agentserve.engine import Event

TEMPLATE = Path(__file__).parent / "assets" / "timeline.html"
MEMORY_STEP_MS = 100


def read_log(path: Path) -> list[Event]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def spans(events: Sequence[Event]) -> list[dict[str, Any]]:
    """One row per session with its waits, prompts, replies and pauses, in milliseconds."""
    requests: dict[str, dict[str, Any]] = {}
    holds: dict[str, list[list[float]]] = {}
    for event in events:
        kind, session = event["event"], str(event.get("session"))
        if kind == "arrive":
            requests[event["id"]] = {"session": session, "at": event["t"], **event, "bumped": 0}
        elif kind == "admit" and "admit" not in requests[event["id"]]:
            requests[event["id"]] |= {"admit": event["t"], "cached": event["cached"]}
        elif kind == "first_token":
            requests[event["id"]]["first"] = event["t"]
        elif kind == "preempt":
            requests[event["id"]]["bumped"] += 1
        elif kind == "finish":
            requests[event["id"]] |= {"done": event["t"], "output": event["output"]}
        elif kind == "hold":
            holds.setdefault(session, []).append([event["t"], event["t"]])
        elif kind == "hold_end" and session in holds:
            holds[session][-1][1] = event["t"]
    rows: dict[str, dict[str, Any]] = {}
    for request in requests.values():
        if "done" not in request:
            continue
        name = request["session"]
        row = rows.setdefault(name, {"name": name, "turns": [], "holds": holds.get(name, [])})
        times = [request["at"], request["admit"], request["first"], request["done"]]
        row["turns"].append(
            [round(t, 1) for t in times]
            + [request["prompt"], request["cached"], request["output"], request["bumped"]]
        )
    for row in rows.values():
        row["holds"] = [[round(a, 1), round(b, 1)] for a, b in row["holds"] if b > a]
    return sorted(rows.values(), key=_family)


def _family(row: dict[str, Any]) -> tuple[int, str]:
    """Agents first, each followed by its subagents, then chat."""
    return (str(row["name"]).startswith("chat"), str(row["name"]))


def memory(events: Sequence[Event], step: float = MEMORY_STEP_MS) -> list[list[float]]:
    """Blocks by state every `step` milliseconds: `[time, running, held, idle]`."""
    points: list[list[float]] = []
    due = 0.0
    last = [0, 0, 0]
    for event in events:
        if event["event"] != "pass":
            continue
        while due < event["t"]:
            points.append([due, *last])
            due += step
        last = [event["running_blocks"], event["held_blocks"], event["idle_blocks"]]
    return points


def render(events: Sequence[Event], title: str, note: str) -> str:
    """Fill the page template. The page needs no network and no other file."""
    passes = [event for event in events if event["event"] == "pass"]
    first = passes[0]
    blocks = sum(first[f"{state}_blocks"] for state in ("running", "held", "idle", "free"))
    turns = [turn for row in spans(events) for turn in row["turns"]]
    prompt, cached = sum(turn[4] for turn in turns), sum(turn[5] for turn in turns)
    data = {
        "title": title,
        "note": note,
        "rows": spans(events),
        "memory": memory(events),
        "blocks": blocks,
        "end": max(turn[3] for turn in turns),
        "tiles": [
            ["Requests", f"{len(turns):,}"],
            ["Passes of the model", f"{len(passes):,}"],
            ["Prompt tokens sent", f"{prompt:,}"],
            ["Served from cache", f"{100 * cached / prompt:.0f}%"],
        ],
    }
    # "</" would end the script element early if it ever appeared in the data.
    packed = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    return TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", packed)
