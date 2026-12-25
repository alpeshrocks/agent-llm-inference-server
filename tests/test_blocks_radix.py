import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from agentserve.blocks import BlockPool
from agentserve.radix import RadixTree

SIZE = 2


def store(pool: BlockPool, tree: RadixTree, tokens: list[int]) -> list[int]:
    """Compute a sequence as a job would: allocate, insert, switch to the shared blocks."""
    own = pool.allocate(len(tokens) // SIZE)
    shared = tree.insert(tokens, own)
    pool.acquire(shared)
    pool.release(own)
    pool.release(shared)
    return shared


def test_block_states() -> None:
    pool = BlockPool(4, 8)
    a, b = pool.allocate(2)
    assert (pool.free, pool.idle, pool.in_use) == (2, 0, 2)
    pool.keep(a)
    pool.release([a, b])
    assert (pool.free, pool.idle, pool.in_use) == (3, 1, 0)
    pool.acquire([a])
    assert (pool.idle, pool.in_use) == (0, 1)
    pool.release([a])
    pool.drop(a)
    assert pool.free == 4


def test_misuse_is_refused() -> None:
    pool = BlockPool(2, 8)
    (block,) = pool.allocate(1)
    with pytest.raises(RuntimeError):
        pool.allocate(2)
    with pytest.raises(RuntimeError):
        pool.drop(block)
    pool.release([block])
    with pytest.raises(RuntimeError):
        pool.release([block])
    with pytest.raises(RuntimeError):
        pool.acquire([block])


def test_longest_prefix_in_whole_blocks() -> None:
    pool = BlockPool(16, SIZE)
    tree = RadixTree(pool)
    blocks = store(pool, tree, [1, 2, 3, 4, 5, 6])
    assert tree.match([1, 2, 3, 4, 9, 9]) == blocks[:2]
    assert tree.match([1, 2, 3, 9]) == blocks[:1]
    assert tree.match([1]) == []
    assert tree.match([9, 9]) == []


def test_duplicate_work_is_dropped() -> None:
    pool = BlockPool(16, SIZE)
    tree = RadixTree(pool)
    first = store(pool, tree, [1, 2, 3, 4])
    second = store(pool, tree, [1, 2, 3, 4, 5, 6])
    assert second[:2] == first
    assert pool.idle == 3
    assert pool.in_use == 0


def test_least_recently_used_tail_goes_first() -> None:
    pool = BlockPool(16, SIZE)
    tree = RadixTree(pool)
    old = store(pool, tree, [1, 2, 3, 4])
    new = store(pool, tree, [5, 6, 7, 8])
    assert tree.evict(1) == 1
    assert tree.match([1, 2, 3, 4]) == old[:1]
    # The match above made the old entry the most recent one.
    assert tree.evict(2) == 2
    assert tree.match([5, 6, 7, 8]) == []
    assert tree.match([1, 2]) == old[:1]
    assert new[0] != old[0]


def test_blocks_in_use_survive_eviction() -> None:
    pool = BlockPool(16, SIZE)
    tree = RadixTree(pool)
    blocks = store(pool, tree, [1, 2, 3, 4])
    pool.acquire(blocks[:1])
    assert tree.evict(10) == 1
    assert tree.match([1, 2, 3, 4]) == blocks[:1]


sequences = st.lists(st.integers(0, 2), min_size=1, max_size=12)
actions = st.lists(
    st.one_of(
        st.tuples(st.just("store"), sequences),
        st.tuples(st.just("match"), sequences),
        st.tuples(st.just("evict"), st.integers(1, 4)),
    ),
    max_size=40,
)


@settings(max_examples=300, deadline=None)
@given(actions)
def test_tree_agrees_with_a_plain_list(steps: list[tuple[str, object]]) -> None:
    """The tree must behave like a dictionary from prefixes to blocks, minus evictions."""
    pool = BlockPool(200, SIZE)
    tree = RadixTree(pool)
    contents: dict[int, tuple[int, ...]] = {}
    for action, value in steps:
        if action == "evict":
            assert isinstance(value, int)
            idle = pool.idle
            assert tree.evict(value) == min(value, idle)
        elif action == "store":
            assert isinstance(value, list)
            for index, block in enumerate(store(pool, tree, value)):
                contents[block] = tuple(value[: (index + 1) * SIZE])
        else:
            assert isinstance(value, list)
            for index, block in enumerate(tree.match(value)):
                assert contents[block] == tuple(value[: (index + 1) * SIZE])
        nodes = list(tree.nodes())
        assert sum(len(node.blocks) for node in nodes) == pool.idle
        assert pool.idle + pool.free == pool.num_blocks
        assert all(len(node.tokens) == len(node.blocks) * SIZE for node in nodes)
        assert all(node.blocks for node in nodes)
