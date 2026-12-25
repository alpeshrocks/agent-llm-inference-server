"""Play sessions against an engine on a simulated clock.

The clock only decides who arrives when. A pass costs a fixed part plus a part per token,
both measured on the real model (results/cost_model.json). Everything counted (tokens,
passes, blocks) is exact for the given script and clock and does not depend on how busy
the machine is.
"""

import heapq
import itertools
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from agentserve.backends.base import Backend, Choice
from agentserve.chat import ChatFormat, Message
from agentserve.config import EngineConfig
from agentserve.engine import Counters, Engine, Event, RejectedError
from agentserve.request import Job, Request
from agentserve.traffic import Session


@dataclass(frozen=True)
class CostModel:
    """Simulated milliseconds for one pass."""

    per_pass: float
    per_token: float

    def __call__(self, tokens: int) -> float:
        return self.per_pass + self.per_token * tokens


@dataclass
class Clock:
    now: float = 0.0

    def __call__(self) -> float:
        return self.now


@dataclass
class Memory:
    """Blocks by state, summed over simulated time."""

    peak_running: int = 0
    peak_held: int = 0
    time: float = 0.0
    running_area: float = 0.0
    held_area: float = 0.0
    idle_area: float = 0.0

    def add(self, engine: Engine, elapsed: float) -> None:
        held = engine.held_blocks()
        running = engine.pool.in_use - held
        self.peak_running = max(self.peak_running, running)
        self.peak_held = max(self.peak_held, held)
        self.time += elapsed
        self.running_area += running * elapsed
        self.held_area += held * elapsed
        self.idle_area += engine.pool.idle * elapsed


@dataclass
class Outcome:
    counters: Counters
    memory: Memory
    jobs: dict[str, Job]
    kinds: dict[str, str]
    duration_ms: float
    events: list[Event]
    evicted: int
    rejected: int


@dataclass
class _Live:
    """A session being played: its conversation so far and who waits for it."""

    script: Session
    context: list[int]
    turn: int = 0
    parent: "_Live | None" = None
    children_left: int = 0


@dataclass
class Simulation:
    backend: Backend
    config: EngineConfig
    cost: CostModel
    chat: ChatFormat
    resend_text: bool = False
    record: bool = False
    clock: Clock = field(default_factory=Clock)

    def run(self, sessions: Sequence[Session]) -> Outcome:
        events: list[Event] = []
        engine = Engine(
            self.backend, self.config, self.clock, events.append if self.record else None
        )
        self._queue: list[tuple[float, int, Callable[[], None]]] = []
        self._order = itertools.count()
        self._engine = engine
        self._owners: dict[str, _Live] = {}
        self._jobs: dict[str, Job] = {}
        self._kinds: dict[str, str] = {}
        self._rejected = 0
        memory = Memory()
        for session in sessions:
            live = _Live(session, [])
            self._at(session.start_ms, lambda live=live: self._ask(live))  # type: ignore[misc]

        while self._queue or engine.busy:
            while self._queue and self._queue[0][0] <= self.clock.now:
                heapq.heappop(self._queue)[2]()
            done = engine.begin()
            if done is None:
                self._sleep(engine, memory)
                continue
            elapsed = self.cost(done.tokens)
            memory.add(engine, elapsed)
            self.clock.now += elapsed
            for job in engine.end(done).finished:
                self._answered(self._owners.pop(job.id), job)
        return Outcome(
            engine.counters,
            memory,
            self._jobs,
            self._kinds,
            self.clock.now,
            events,
            engine.tree.evicted,
            self._rejected,
        )

    def _sleep(self, engine: Engine, memory: Memory) -> None:
        """Nothing to compute: jump to the next arrival or the end of the next hold."""
        times = [self._queue[0][0]] if self._queue else []
        wakeup = engine.next_wakeup()
        if wakeup is not None and engine.busy:
            times.append(wakeup)
        if not times:
            raise RuntimeError("the engine is stuck: work is waiting and nothing can wake it")
        elapsed = max(0.0, min(times) - self.clock.now)
        memory.add(engine, elapsed)
        self.clock.now += elapsed

    def _at(self, time: float, action: Callable[[], None]) -> None:
        heapq.heappush(self._queue, (time, next(self._order), action))

    def _ask(self, live: _Live) -> None:
        turn = live.script.turns[live.turn]
        for message in turn.messages:
            live.context += self.chat.message(message)
        # An agent calls tools until its last turn. The server can see a tool call and knows
        # the agent will be back. It cannot know that a person will write again.
        last = live.turn == len(live.script.turns) - 1
        comes_back = not last and live.script.kind != "chat"
        opening = "<|call|>" if comes_back else "<|answer|>"
        live.context.append(self.chat.tokenizer.special_id(opening))
        request = Request(
            id=f"{live.script.id}/{live.turn}",
            prompt=tuple(live.context),
            max_new_tokens=turn.reply,
            choice=Choice(text_only=True),
            session=live.script.id,
            returns=lambda _: comes_back,
        )
        try:
            job = self._engine.submit(request)
        except RejectedError:
            self._rejected += 1  # the conversation outgrew the context; the session ends
            return
        self._owners[request.id] = live
        self._kinds[request.id] = live.script.kind
        self._jobs[request.id] = job

    def _answered(self, live: _Live, job: Job) -> None:
        reply = job.output
        if self.resend_text:
            text = self.chat.text(reply)
            reply = self.chat.message(Message("assistant", text))[1:-1]
        live.context += [*reply, self.chat.end]
        turn = live.script.turns[live.turn]
        live.turn += 1
        if turn.children:
            live.children_left = len(turn.children)
            for child in turn.children:
                start = list(live.context) if child.forks else []
                branch = _Live(child, start, parent=live)
                self._at(self.clock.now, lambda branch=branch: self._ask(branch))  # type: ignore[misc]
        elif live.turn < len(live.script.turns):
            self._at(self.clock.now + turn.pause_ms, lambda: self._ask(live))
        elif live.parent is not None:
            parent = live.parent
            parent.children_left -= 1
            if parent.children_left == 0 and parent.turn < len(parent.script.turns):
                self._at(self.clock.now, lambda: self._ask(parent))
