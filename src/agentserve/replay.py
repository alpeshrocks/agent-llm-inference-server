"""Replay the shape of recorded agent runs from sibling repositories.

`extract` reads transcripts written by coding-agent-from-scratch and keeps numbers only:
how long each prompt was, how long each reply was and how long each tool took. No text is
copied. The agents in those runs were scripted, not language models, but the prompts were
really assembled and the tools really ran.

Recorded prompts have 1,900 to 3,000 tokens, far over the 256 of the small model, so the
replay runs on the fake back end. Counts of tokens, passes and blocks do not need a model.
"""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from agentserve.chat import ChatFormat, Message
from agentserve.traffic import Session, Turn

SOURCES = (
    "coding-agent-from-scratch/results/harness/scripted-solution",
    "coding-agent-from-scratch/results/harness/wrong-first-gate-on",
    "coding-agent-from-scratch/results/harness/wrong-first-gate-off",
)


def extract(root: Path) -> list[dict[str, Any]]:
    """One record per run: prompt tokens, reply tokens and tool time for every model call."""
    runs = []
    for source in SOURCES:
        for path in sorted((root / source).glob("trajectories/*/*.jsonl")):
            calls: list[dict[str, float]] = []
            for line in path.read_text(encoding="utf-8").splitlines():
                event = json.loads(line)
                if event.get("kind") == "model_call":
                    usage = event["usage"]
                    calls.append(
                        {
                            "prompt": usage["input_tokens"],
                            "reply": usage["output_tokens"],
                            "tool_ms": 0.0,
                        }
                    )
                elif event.get("kind") == "tool_call" and calls:
                    calls[-1]["tool_ms"] = round(calls[-1]["tool_ms"] + event["latency_ms"], 1)
            runs.append({"run": f"{Path(source).name}/{path.parent.name}", "calls": calls})
    return runs


def shared_system_tokens(runs: Sequence[dict[str, Any]]) -> int:
    """The runs share one system prompt and tool list. Its length was not recorded.

    The shortest first prompt, less 60 tokens for the shortest task, is a careful guess.
    """
    return int(min(run["calls"][0]["prompt"] for run in runs)) - 60


class _Filler:
    """Makes messages of an exact token length that differ from each other."""

    def __init__(self, chat: ChatFormat) -> None:
        self.chat = chat
        self.count = 0

    def message(self, role: Any, tokens: int) -> Message:
        """Digits are single tokens in this tokenizer, so length is easy to control."""
        self.count += 1
        digits = f"{self.count:06d}"
        body = (digits * (tokens // 6 + 1))[: max(1, tokens - 1)]
        return Message(role, body)


def sessions(runs: Sequence[dict[str, Any]], chat: ChatFormat, gap_ms: float) -> list[Session]:
    """Start one recorded run every `gap_ms`. Prompt growth, replies and tool times are kept."""
    filler = _Filler(chat)
    system = filler.message("system", shared_system_tokens(runs))
    made = []
    for index, run in enumerate(runs):
        turns = []
        used = 0
        for step, call in enumerate(run["calls"]):
            head = (system,) if step == 0 else ()
            fixed = sum(len(chat.message(m)) for m in head) + 1
            new = max(2, call["prompt"] - used - fixed)
            message = filler.message("tool" if step else "user", new)
            turn = Turn((*head, message), max(1, call["reply"]), call["tool_ms"])
            used += fixed + len(chat.message(message)) + turn.reply + 1
            turns.append(turn)
        made.append(Session(f"{index:02d}-{run['run']}", "agent", index * gap_ms, tuple(turns)))
    return made
