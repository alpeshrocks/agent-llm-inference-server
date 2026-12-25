"""Synthetic traffic: agents with tools and subagents, and ordinary chat.

A session is a fixed script of what the user, the tools and the clock do. What the model
says is not scripted, only how long it speaks, so every policy is asked for exactly the
same work. Everything is made up from word lists and a seed.

The model has a context of 256 tokens. A real agent carries thousands. The shapes are
therefore scaled down: a shared system prompt of about 60 tokens, short tool results, and
up to six turns.
"""

import random
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace
from typing import Literal

from agentserve.chat import ChatFormat, Message

Kind = Literal["agent", "subagent", "chat"]

AGENT_SYSTEMS = (
    "find_customer get_invoice refund_order send_mail You help the billing team. Look up the "
    "customer first. Never refund twice. Ask before you send mail. Reply with one tool call "
    "at a time, and stop when the request is done.",
    "read_file search_code edit_file run_tests You fix bugs in a small library. Read before you "
    "edit. Change as little as you can. Run the tests after each edit and stop when they are "
    "all green. Reply with one tool call.",
    "search_docs open_page add_note write_report You collect facts for a short report. Open a "
    "page before you cite it. Note the source of each fact. Stop when you have three good "
    "sources. Reply with one tool call.",
)
CHAT_SYSTEM = "You are a kind helper. Keep it short."
_NOUNS = [
    "order",
    "invoice",
    "parser",
    "queue",
    "ticket",
    "ledger",
    "report",
    "cache",
    "printer",
    "garden",
    "boat",
    "lamp",
]
_NAMES = [
    "Ann",
    "Ben",
    "Cleo",
    "Dan",
    "Eva",
    "Finn",
    "Gus",
    "Hana",
    "Ivo",
    "June",
    "Kai",
    "Lena",
    "Max",
    "Nora",
    "Otto",
    "Pia",
]
_VERBS = ["check", "fix", "find", "move", "close", "open", "compare", "count"]
_STATES = ["late", "broken", "paid", "missing", "green", "old", "empty", "ready", "slow", "lost"]


@dataclass(frozen=True)
class Turn:
    """New messages, a reply of `reply` tokens, then a pause before the next turn.

    With `children`, the pause lasts until all subagents have finished.
    """

    messages: tuple[Message, ...]
    reply: int
    pause_ms: float = 0.0
    children: tuple["Session", ...] = ()


@dataclass(frozen=True)
class Session:
    """`forks` means the session starts from its parent's conversation so far."""

    id: str
    kind: Kind
    start_ms: float
    turns: tuple[Turn, ...]
    forks: bool = False


@dataclass(frozen=True)
class TrafficConfig:
    """Rates are for one simulated minute. Pauses are medians of a log-normal draw.

    Tools usually answer within a second or two, with a long tail. People need several
    seconds to read and type. These are assumptions, not measurements.
    """

    minutes: float = 1.0
    agents_per_minute: float = 60.0
    chats_per_minute: float = 0.0
    tool_pause_ms: float = 1200.0
    think_pause_ms: float = 6000.0
    pause_spread: float = 0.8
    fan_out: float = 0.3
    subagents: int = 3


@dataclass
class _Writer:
    rng: random.Random
    config: TrafficConfig
    limit: int
    chat: ChatFormat
    ids: Iterator[int] = field(default_factory=lambda: iter(range(10**9)))

    def sentence(self, low: int, high: int) -> str:
        r = self.rng
        words = [r.choice(_NAMES)]
        while len(words) < r.randint(low, high):
            words += [r.choice(_VERBS), "the", r.choice(_STATES), r.choice(_NOUNS)]
        return " ".join(words) + f" {r.randint(10, 99)}."

    def pause(self, median: float) -> float:
        return median * self.rng.lognormvariate(0.0, self.config.pause_spread)

    def size(self, turn: Turn) -> int:
        """Tokens a turn adds: its messages, the opening mark, the reply and the end mark."""
        return sum(len(self.chat.message(m)) for m in turn.messages) + turn.reply + 2

    def agent(self, start: float) -> Session:
        r = self.rng
        name = f"agent-{next(self.ids):03d}"
        system = Message("system", r.choice(AGENT_SYSTEMS))
        turns: list[Turn] = []
        used = 0
        forked = False
        for index in range(r.randint(3, 6)):
            ask = Message("tool" if index else "user", self.sentence(6, 14))
            messages = (ask,) if index else (system, ask)
            turn = Turn(messages, r.randint(8, 16), self.pause(self.config.tool_pause_ms))
            if used + self.size(turn) > self.limit:
                break
            used += self.size(turn)
            if index and not forked and r.random() < self.config.fan_out:
                children = self.subagents(name, used)
                turn, forked = replace(turn, children=children), bool(children)
            turns.append(turn)
        turns[-1] = replace(turns[-1], pause_ms=0.0, children=())
        return Session(name, "agent", start, tuple(turns))

    def subagents(self, parent: str, used: int) -> tuple[Session, ...]:
        """Subagents that inherit the parent's conversation and get one task each."""
        children = []
        for index in range(self.config.subagents):
            turns, size = [], used
            for step in range(2):
                task = Message("tool" if step else "user", self.sentence(5, 9))
                turn = Turn((task,), self.rng.randint(8, 14), self.pause(self.config.tool_pause_ms))
                size += self.size(turn)
                if size > self.limit:
                    break
                turns.append(turn)
            if turns:
                turns[-1] = replace(turns[-1], pause_ms=0.0)
                name = f"{parent}.{index}"
                children.append(Session(name, "subagent", 0.0, tuple(turns), forks=True))
        return tuple(children)

    def person(self, start: float) -> Session:
        r = self.rng
        name = f"chat-{next(self.ids):03d}"
        turns: list[Turn] = []
        used = 0
        for index in range(r.randint(1, 4)):
            ask = Message("user", self.sentence(8, 24))
            messages = (ask,) if index else (Message("system", CHAT_SYSTEM), ask)
            turn = Turn(messages, r.randint(20, 48), self.pause(self.config.think_pause_ms))
            if used + self.size(turn) > self.limit:
                break
            used += self.size(turn)
            turns.append(turn)
        turns[-1] = replace(turns[-1], pause_ms=0.0)
        return Session(name, "chat", start, tuple(turns))


def generate(
    config: TrafficConfig, seed: int, chat: ChatFormat, max_context: int = 256
) -> list[Session]:
    """Sessions with random (Poisson) arrival times, in order of arrival."""
    rng = random.Random(seed)  # noqa: S311 - synthetic data, not a secret
    writer = _Writer(rng, config, max_context, chat)
    sessions: list[Session] = []
    for rate, make in (
        (config.agents_per_minute, writer.agent),
        (config.chats_per_minute, writer.person),
    ):
        time = 0.0
        while rate > 0:
            time += rng.expovariate(rate) * 60_000
            if time >= config.minutes * 60_000:
                break
            sessions.append(make(time))
    return sorted(sessions, key=lambda session: session.start_ms)


def count_requests(sessions: Sequence[Session]) -> int:
    return sum(1 + count_requests(turn.children) for session in sessions for turn in session.turns)
