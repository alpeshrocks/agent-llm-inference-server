from dataclasses import replace

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from agentserve.backends.base import Choice
from agentserve.backends.fake import FakeBackend
from agentserve.config import POLICIES, EngineConfig, policy
from agentserve.engine import Engine, RejectedError
from agentserve.exactness import plain_reply
from agentserve.request import Request

SMALL = EngineConfig(num_blocks=12, block_size=4, max_batch=4, max_pass_tokens=16)


class Harness:
    """An engine on the fake model with a clock that moves one tick per pass."""

    def __init__(self, config: EngineConfig, context: int = 40) -> None:
        self.now = 0.0
        self.backend = FakeBackend(max_context=context)
        self.events: list[dict[str, object]] = []
        self.engine = Engine(self.backend, config, lambda: self.now, self.events.append)

    def drain(self, limit: int = 5000) -> None:
        for _ in range(limit):
            if not self.engine.busy:
                return
            self.engine.step()
            self.check()
            self.now += 1
        raise AssertionError("the engine made no progress")

    def check(self) -> None:
        engine = self.engine
        pool = engine.pool
        users = [0] * pool.num_blocks
        for owner in [job.blocks for job in engine.running] + [
            hold.blocks for hold in engine.holds.values()
        ]:
            for block in owner:
                users[block] += 1
        stored = {block for node in engine.tree.nodes() for block in node.blocks}
        for block, count in enumerate(users):
            assert pool.refs(block) == count
            assert pool.is_cached(block) == (block in stored)
        # Idle blocks can always be evicted: nothing in use hangs below them.
        for node in engine.tree.nodes():
            refs = [pool.refs(block) for block in node.blocks]
            assert refs == sorted(refs, reverse=True)
            for child in node.children.values():
                assert pool.refs(child.blocks[0]) <= refs[-1]


prompts = st.lists(st.integers(0, 1), min_size=1, max_size=24)
mixes = st.lists(
    st.tuples(prompts, st.integers(1, 14), st.integers(0, 12), st.booleans()),
    min_size=1,
    max_size=14,
)


@settings(max_examples=250, deadline=None)
@given(mixes, st.sampled_from(POLICIES), st.integers(10, 30), st.integers(1, 6))
def test_every_policy_gives_the_plain_tokens(
    mix: list[tuple[list[int], int, int, bool]], name: str, blocks: int, batch: int
) -> None:
    """Any mix, any policy, any memory size: same tokens as one plain request at a time."""
    base = replace(SMALL, num_blocks=blocks, max_batch=batch)
    harness = Harness(policy(name, base, hold_ms=20))
    engine = harness.engine
    todo = sorted(enumerate(mix), key=lambda item: item[1][2])
    jobs = []
    while todo or engine.busy:
        while todo and todo[0][1][2] <= harness.now:
            index, (prompt, count, _, returns) = todo.pop(0)
            request = Request(
                f"r{index}",
                tuple(prompt),
                count,
                session=f"s{index % 3}",
                returns=lambda _, again=returns: again,
            )
            jobs.append(engine.submit(request))
        engine.step()
        harness.check()
        harness.now += 1
        assert harness.now < 5000
    assert len(jobs) == len(mix)
    for job in jobs:
        want = plain_reply(
            harness.backend, job.request.prompt, job.request.max_new_tokens, job.request.choice
        )
        assert job.output == want
    harness.now += 100
    engine._expire_holds()
    assert engine.pool.in_use == 0


def test_preemption_happens_and_changes_nothing() -> None:
    harness = Harness(policy("continuous", SMALL, 0))
    jobs = [harness.engine.submit(Request(f"r{i}", (i, 1, 2, 3), 14)) for i in range(4)]
    harness.drain()
    assert harness.engine.counters.preemptions > 0
    assert harness.engine.counters.recomputed > 0
    for job in jobs:
        assert job.output == plain_reply(harness.backend, job.request.prompt, 14, Choice())


def test_sampling_does_not_depend_on_the_batch() -> None:
    request = Request("a", (1, 2, 3), 6, Choice(temperature=0.8, seed=5))
    alone, crowded = Harness(SMALL), Harness(SMALL)
    first = alone.engine.submit(request)
    alone.drain()
    crowded.engine.submit(Request("b", (7, 7), 9))
    second = crowded.engine.submit(request)
    crowded.drain()
    assert first.output == second.output


def test_second_turn_reuses_the_first() -> None:
    harness = Harness(replace(SMALL, num_blocks=30))
    first = harness.engine.submit(Request("a", tuple(range(10)), 6))
    harness.drain()
    second = harness.engine.submit(Request("b", (*first.tokens, 50, 51), 2))
    harness.drain()
    # 15 tokens were computed in turn one, which is three full blocks of four.
    assert second.cached_tokens == 12
    assert harness.engine.counters.prompt_computed == 10 + 18 - 12


def test_parallel_subagents_compute_their_shared_prefix_once() -> None:
    shared = tuple(range(20))
    computed = {}
    for wait in (True, False):
        harness = Harness(replace(SMALL, num_blocks=60, wait_for_shared_prefix=wait))
        for index in range(4):
            harness.engine.submit(Request(f"r{index}", (*shared, 100 + index), 2))
        harness.drain()
        computed[wait] = harness.engine.counters.prompt_computed
    assert computed[True] == 21 + 3 * 1
    assert computed[False] > computed[True]


def _two_turns(mode: str) -> Harness:
    config = policy(mode, replace(SMALL, num_blocks=12), hold_ms=100)
    harness = Harness(config)
    harness.engine.submit(
        Request("agent/0", tuple(range(20)), 4, session="agent", returns=lambda _: True)
    )
    harness.drain()
    return harness


def test_hard_hold_makes_others_wait_and_soft_hold_does_not() -> None:
    for mode, admitted in (("hold", 1), ("soft hold", 2)):
        harness = _two_turns(mode)
        assert harness.engine.held_blocks() == 5
        harness.engine.submit(Request("x", tuple(range(90, 98)), 8))
        harness.engine.submit(Request("y", tuple(range(60, 80)), 4))
        harness.engine.step()
        assert len(harness.engine.running) == admitted
        harness.drain()


def test_soft_hold_is_not_given_up_in_vain() -> None:
    harness = _two_turns("soft hold")
    harness.engine.submit(Request("x", tuple(range(80, 98)), 6))
    harness.engine.step()
    # Five held, five running, two free: even without the hold there is no room for eight.
    harness.engine.submit(Request("y", tuple(range(40, 72)), 2))
    harness.engine.step()
    assert len(harness.engine.running) == 1
    assert harness.engine.held_blocks() == 5


def test_hold_is_used_by_the_next_turn() -> None:
    harness = _two_turns("hold")
    prompt = (*range(20), 1, 2)
    job = harness.engine.submit(Request("agent/1", prompt, 2, session="agent"))
    harness.drain()
    assert job.cached_tokens == 20
    assert harness.engine.counters.holds_used == 1
    assert harness.engine.held_blocks() == 0


def test_hold_expires() -> None:
    harness = _two_turns("hold")
    assert harness.engine.next_wakeup() is not None
    harness.now += 200
    harness.engine.step()
    assert harness.engine.counters.holds_expired == 1
    assert harness.engine.pool.in_use == 0


def test_hold_is_broken_when_nothing_else_can_run() -> None:
    harness = _two_turns("hold")
    harness.engine.submit(Request("big", tuple(range(100, 136)), 4))
    harness.drain()
    assert harness.engine.counters.holds_broken == 1


def test_impossible_requests_are_rejected() -> None:
    engine = Harness(replace(SMALL, num_blocks=5, max_waiting=1)).engine
    for prompt, count in (((), 3), ((1,), 0), (tuple(range(39)), 2), (tuple(range(20)), 1)):
        with pytest.raises(RejectedError) as error:
            engine.submit(Request("bad", prompt, count))
        assert not error.value.retry
    engine.submit(Request("ok", (1,), 1))
    with pytest.raises(RejectedError) as full:
        engine.submit(Request("late", (1,), 1))
    assert full.value.retry


def test_cancel_frees_memory() -> None:
    harness = Harness(SMALL)
    running = harness.engine.submit(Request("a", (1, 2, 3), 10))
    harness.engine.step()
    waiting = harness.engine.submit(Request("b", (1, 2, 3), 10))
    harness.engine.cancel(running)
    harness.engine.cancel(waiting)
    harness.engine.cancel(waiting)
    assert not harness.engine.busy
    assert harness.engine.pool.in_use == 0
    assert running.finish_reason == "cancelled"


def test_stop_token_ends_a_reply() -> None:
    harness = Harness(SMALL)
    prompt = (4, 5, 6)
    second = plain_reply(harness.backend, prompt, 2, Choice())[1]
    job = harness.engine.submit(Request("a", prompt, 9, stop_ids=frozenset({second})))
    harness.drain()
    assert job.finish_reason == "stop"
    assert job.output[-1] == second
    assert len(job.output) == 2


def test_static_batch_waits_for_its_slowest_member() -> None:
    harness = Harness(policy("static batches", replace(SMALL, num_blocks=40), 0))
    harness.engine.submit(Request("short", (1,), 1))
    harness.engine.submit(Request("long", (2,), 10))
    harness.engine.step()
    late = harness.engine.submit(Request("late", (3,), 1))
    for _ in range(9):
        assert late not in harness.engine.running
        harness.engine.step()
    harness.drain()
    assert late.finish_reason == "length"
