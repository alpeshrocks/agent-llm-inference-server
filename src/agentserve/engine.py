"""The scheduler: which tokens to compute in the next pass, and in which blocks.

One call to `step` is one pass of the model. Requests join and leave between passes
(iteration-level scheduling, Orca, Yu et al., 2022). Long prompts are cut into chunks so
that they cannot stall replies in progress (Sarathi-Serve, Agrawal et al., 2024).

The engine never reads a wall clock itself. The caller supplies `clock`, so the same code
runs live and in a simulation.
"""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from agentserve.backends.base import Backend, Slice
from agentserve.blocks import BlockPool
from agentserve.config import EngineConfig
from agentserve.radix import RadixTree
from agentserve.request import FinishReason, Job, Request

Event = dict[str, Any]


class RejectedError(Exception):
    """The request can never run, or the queue is full (`retry` is then true)."""

    def __init__(self, message: str, retry: bool = False) -> None:
        super().__init__(message)
        self.retry = retry


@dataclass
class Counters:
    passes: int = 0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    prompt_computed: int = 0
    recomputed: int = 0
    decoded: int = 0
    preemptions: int = 0
    holds: int = 0
    holds_used: int = 0
    holds_expired: int = 0
    holds_broken: int = 0

    @property
    def computed(self) -> int:
        return self.prompt_computed + self.recomputed + self.decoded


@dataclass
class Hold:
    """Blocks kept for a session whose tool is still running."""

    blocks: list[int]
    expires: float


@dataclass(frozen=True)
class Pass:
    """A computed pass whose tokens have not been handed out yet."""

    plan: list[tuple[Job, int]]
    chosen: list[int | None]

    @property
    def tokens(self) -> int:
        return sum(count for _, count in self.plan)


@dataclass(frozen=True)
class PassReport:
    tokens: int
    batch: int
    emitted: list[tuple[Job, int]]
    finished: list[Job]


class Engine:
    def __init__(
        self,
        backend: Backend,
        config: EngineConfig,
        clock: Callable[[], float],
        log: Callable[[Event], None] | None = None,
    ) -> None:
        backend.prepare(config.num_blocks, config.block_size)
        self.backend = backend
        self.config = config
        self.clock = clock
        self.pool = BlockPool(config.num_blocks, config.block_size)
        self.tree = RadixTree(self.pool)
        self.waiting: deque[Job] = deque()
        self.running: list[Job] = []
        self.holds: dict[str, Hold] = {}
        self.counters = Counters()
        self._log = log

    # ------------------------------------------------------------------- requests

    def submit(self, request: Request) -> Job:
        total = len(request.prompt) + request.max_new_tokens
        if not request.prompt or request.max_new_tokens < 1:
            raise RejectedError("a request needs a prompt and at least one new token")
        if total > self.backend.max_context:
            raise RejectedError(
                f"prompt and reply need {total} tokens; the context is {self.backend.max_context}"
            )
        if self.pool.blocks_for(total) > self.pool.num_blocks:
            raise RejectedError(f"{total} tokens do not fit in the whole cache")
        if len(self.waiting) >= self.config.max_waiting:
            raise RejectedError("the queue is full", retry=True)
        job = Job(request, self.clock(), self.counters.computed)
        self.waiting.append(job)
        self.counters.prompt_tokens += job.prompt_length
        if request.session in self.holds:
            self.holds[request.session].expires = float("inf")
        self._emit("arrive", job, prompt=job.prompt_length)
        return job

    def cancel(self, job: Job) -> None:
        """Drop a request, for example because its client went away."""
        if job.finish_reason is not None:
            return
        if job in self.running:
            self.running.remove(job)
        else:
            self.waiting.remove(job)
        self._finish(job, "cancelled")

    @property
    def busy(self) -> bool:
        return bool(self.waiting or self.running)

    # ----------------------------------------------------------------------- pass

    def step(self) -> PassReport | None:
        """Run one pass. Returns None when there is nothing to compute."""
        done = self.begin()
        return None if done is None else self.end(done)

    def begin(self) -> Pass | None:
        """Schedule and compute a pass.

        `step` is split in two so that a simulation can advance its clock by the cost of
        the pass before `end` stamps the results.
        """
        self._expire_holds()
        self._admit()
        self._grow_running()
        plan = self._plan()
        if not plan:
            return None
        chosen = self.backend.forward([self._slice(job, count) for job, count in plan])
        self.counters.passes += 1
        for job, count in plan:
            self._count(job, count)
            job.computed += count
        return Pass(plan, chosen)

    def end(self, done: Pass) -> PassReport:
        """Hand out the tokens of a pass and retire finished requests."""
        emitted: list[tuple[Job, int]] = []
        finished: list[Job] = []
        for (job, _), token in zip(done.plan, done.chosen, strict=True):
            if job.finish_reason is not None or token is None:
                continue
            if self.config.prefix_reuse and not job.output:
                self._store(job)
            job.tokens.append(token)
            emitted.append((job, token))
            if job.first_token_at is None:
                job.first_token_at = self.clock()
                job.work_at_first_token = self.counters.computed
                self._emit("first_token", job)
            reason = self._stop_reason(job, token)
            if reason is not None:
                self.running.remove(job)
                self._finish(job, reason)
                finished.append(job)
        self._emit_pass(done.plan)
        return PassReport(done.tokens, len(done.plan), emitted, finished)

    def _plan(self) -> list[tuple[Job, int]]:
        """Replies in progress go first, then prompt chunks in order of admission."""
        budget = self.config.max_pass_tokens
        plan = [(job, 1) for job in self.running if job.remaining == 1][:budget]
        budget -= len(plan)
        for job in self.running:
            if job.remaining > 1 and budget > 0:
                count = min(job.remaining, budget)
                plan.append((job, count))
                budget -= count
        return plan

    def _slice(self, job: Job, count: int) -> Slice:
        end = job.computed + count
        return Slice(
            tokens=tuple(job.tokens[job.computed : end]),
            start=job.computed,
            blocks=tuple(job.blocks[: self.pool.blocks_for(end)]),
            choice=job.request.choice if end == len(job.tokens) else None,
        )

    def _count(self, job: Job, count: int) -> None:
        start, end = job.computed, job.computed + count
        again = max(0, min(end, job.furthest) - start)
        prompt = max(0, min(end, job.prompt_length) - max(start, job.furthest))
        self.counters.recomputed += again
        self.counters.prompt_computed += prompt
        self.counters.decoded += count - again - prompt
        job.furthest = max(job.furthest, end)

    @staticmethod
    def _stop_reason(job: Job, token: int) -> FinishReason | None:
        if token in job.request.stop_ids:
            return "stop"
        return "length" if len(job.output) >= job.request.max_new_tokens else None

    # ------------------------------------------------------------------ admission

    def _admit(self) -> None:
        """Start waiting requests in order of arrival while slots and memory allow.

        Nobody overtakes a request that is short of memory. A request may be overtaken
        while it waits for a prefix that a running request is computing right now.
        """
        if self.config.batching == "static" and self.running:
            return
        for job in list(self.waiting):
            if len(self.running) >= self.config.max_batch:
                return
            if self._prefix_in_progress(job):
                continue
            if not self._try_admit(job):
                return
            self.waiting.remove(job)
            self.running.append(job)

    def _try_admit(self, job: Job) -> bool:
        cached: list[int] = []
        if self.config.prefix_reuse:
            # The last token is always computed, because its output picks the next one.
            cached = self.tree.match(job.tokens[:-1])
            self.pool.acquire(cached)
        need = self.pool.blocks_for(len(job.tokens)) - len(cached)
        # While others run, leave one spare block so the newcomer is not preempted at once.
        spare = 1 if self.running else 0
        if not self._make_room(need + spare, for_waiting=True):
            self.pool.release(cached)
            return False
        job.blocks = cached + self.pool.allocate(need)
        job.computed = len(cached) * self.pool.block_size
        if job.cached_tokens is None:
            job.cached_tokens = job.computed
            self.counters.cached_tokens += job.computed
            job.furthest = job.computed
        self._emit("admit", job, cached=job.computed)
        self._end_hold(job.request.session, "used")
        return True

    def _prefix_in_progress(self, job: Job) -> bool:
        """Would waiting a moment let this job reuse what a running prompt is computing?

        Parallel subagents arrive together with the same long prefix. Without this check
        all of them miss, because none has finished the prefix yet.
        """
        config = self.config
        if not (config.prefix_reuse and config.wait_for_shared_prefix):
            return False
        prompts = [other for other in self.running if other.in_prompt]
        if not prompts:
            return False
        size = self.pool.block_size
        stored = len(self.tree.match(job.tokens[:-1])) * size
        return any(
            _shared(job.tokens[:-1], other.tokens) // size * size > stored for other in prompts
        )

    # --------------------------------------------------------------------- memory

    def _make_room(self, count: int, for_waiting: bool) -> bool:
        """Get `count` free blocks from idle cache, and from holds where the policy allows."""
        pool = self.pool
        may_break = not for_waiting or self.config.hold_mode == "soft" or not self.running
        # Holds are only given up when that is enough; otherwise they would be lost for nothing.
        if may_break and pool.free + pool.idle + self.held_blocks() >= count:
            while pool.free + pool.idle < count and self.holds:
                oldest = min(self.holds, key=lambda name: self.holds[name].expires)
                self._end_hold(oldest, "broken")
        if pool.free + pool.idle < count:
            return False
        if pool.free < count:
            self.tree.evict(count - pool.free)
        return pool.free >= count

    def _grow_running(self) -> None:
        """Give every running job the blocks for its known tokens, oldest job first.

        When memory runs out the newest job is preempted: its blocks go back and it is
        computed again later. The oldest job is never the victim while others run, so
        there is always progress.
        """
        for job in list(self.running):
            while job in self.running and self.pool.blocks_for(len(job.tokens)) > len(job.blocks):
                if self._make_room(1, for_waiting=False):
                    job.blocks += self.pool.allocate(1)
                else:
                    self._preempt(self.running[-1])

    def _preempt(self, job: Job) -> None:
        self.running.remove(job)
        self._emit("preempt", job)
        if self.config.prefix_reuse:
            self._store(job)
        self.pool.release(job.blocks)
        job.blocks, job.computed = [], 0
        job.preemptions += 1
        self.counters.preemptions += 1
        self.waiting.appendleft(job)

    def _store(self, job: Job) -> None:
        """Put the full blocks of a job into the tree and drop duplicates it computed."""
        full = job.computed // self.pool.block_size
        own = job.blocks[:full]
        shared = self.tree.insert(job.tokens[: full * self.pool.block_size], own)
        self.pool.acquire(shared)
        self.pool.release(own)
        job.blocks[:full] = shared

    def _finish(self, job: Job, reason: FinishReason) -> None:
        job.finish_reason, job.finished_at = reason, self.clock()
        session = job.request.session
        if self.config.prefix_reuse and job.blocks:
            self._store(job)
            wants_hold = self.config.hold_ms > 0 and session is not None and reason != "cancelled"
            if wants_hold and session is not None and job.request.returns(job.output):
                self._end_hold(session, "used")
                full = job.blocks[: job.computed // self.pool.block_size]
                self.pool.acquire(full)
                self.holds[session] = Hold(full, self.clock() + self.config.hold_ms)
                self.counters.holds += 1
                self._emit("hold", job, blocks=len(full))
        self.pool.release(job.blocks)
        job.blocks = []
        self._emit("finish", job, output=len(job.output), reason=reason)

    # ---------------------------------------------------------------------- holds

    def next_wakeup(self) -> float | None:
        """When the earliest hold runs out; a caller with nothing to do can sleep until then."""
        times = [hold.expires for hold in self.holds.values() if hold.expires != float("inf")]
        return min(times, default=None)

    def _expire_holds(self) -> None:
        now = self.clock()
        for session in [name for name, hold in self.holds.items() if hold.expires <= now]:
            self._end_hold(session, "expired")

    def _end_hold(self, session: str | None, why: str) -> None:
        if session is None or session not in self.holds:
            return
        self.pool.release(self.holds.pop(session).blocks)
        field = f"holds_{why}"
        setattr(self.counters, field, getattr(self.counters, field) + 1)
        if self._log is not None:
            self._log({"event": "hold_end", "t": self.clock(), "session": session, "why": why})

    def held_blocks(self) -> int:
        """Blocks that only a hold keeps in memory."""
        running = {block for job in self.running for block in job.blocks}
        held = {block for hold in self.holds.values() for block in hold.blocks}
        return len(held - running)

    # ------------------------------------------------------------------------ log

    def _emit(self, event: str, job: Job, **data: object) -> None:
        if self._log is not None:
            session = job.request.session
            self._log({"event": event, "t": self.clock(), "id": job.id, "session": session, **data})

    def _emit_pass(self, plan: list[tuple[Job, int]]) -> None:
        if self._log is not None:
            held = self.held_blocks()
            self._log(
                {
                    "event": "pass",
                    "t": self.clock(),
                    "tokens": {job.id: count for job, count in plan},
                    "waiting": len(self.waiting),
                    "running_blocks": self.pool.in_use - held,
                    "held_blocks": held,
                    "idle_blocks": self.pool.idle,
                    "free_blocks": self.pool.free,
                }
            )


def _shared(a: list[int], b: list[int]) -> int:
    """Length of the common prefix."""
    count = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        count += 1
    return count
