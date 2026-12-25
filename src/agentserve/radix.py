"""A radix tree from token prefixes to cache blocks.

The idea is RadixAttention from SGLang (Zheng et al., 2023): keep the cache of finished
requests, find the longest stored prefix of a new prompt, and evict the least recently
used leaf when memory is short. Two choices follow vLLM's prefix cache instead: only full
blocks are stored, and eviction trims a leaf from its tail, because the last block of a
long prompt is the one least likely to be shared.
"""

import heapq
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field

from agentserve.blocks import BlockPool

Tokens = tuple[int, ...]


@dataclass(eq=False)
class Node:
    """One edge of the tree: a run of whole blocks and the tokens they contain."""

    tokens: Tokens
    blocks: list[int]
    parent: "Node | None"
    last_used: int = 0
    children: dict[Tokens, "Node"] = field(default_factory=dict)


class RadixTree:
    def __init__(self, pool: BlockPool) -> None:
        self.pool = pool
        self.size = pool.block_size
        self.root = Node((), [], None)
        self.evicted = 0
        self._tick = 0

    def _walk(self, tokens: Sequence[int]) -> tuple[Node, list[int], int]:
        """Follow full blocks of `tokens`; split an edge when the match ends inside it.

        Returns the deepest matched node, the matched blocks and the matched length.
        Every node on the way is marked as just used.
        """
        self._tick += 1
        node, blocks, position = self.root, list[int](), 0
        usable = len(tokens) // self.size * self.size
        while position < usable:
            child = node.children.get(tuple(tokens[position : position + self.size]))
            if child is None:
                break
            matched = 0
            limit = min(len(child.tokens), usable - position)
            while matched < limit and child.tokens[matched : matched + self.size] == tuple(
                tokens[position + matched : position + matched + self.size]
            ):
                matched += self.size
            if matched < len(child.tokens):
                child = self._split(child, matched)
            child.last_used = self._tick
            blocks += child.blocks
            position += matched
            node = child
        return node, blocks, position

    def _split(self, node: Node, length: int) -> Node:
        """Cut an edge in two at a block boundary and return the upper part."""
        assert node.parent is not None
        count = length // self.size
        upper = Node(node.tokens[:length], node.blocks[:count], node.parent, node.last_used)
        node.parent.children[upper.tokens[: self.size]] = upper
        node.tokens, node.blocks, node.parent = node.tokens[length:], node.blocks[count:], upper
        upper.children[node.tokens[: self.size]] = node
        return upper

    def match(self, tokens: Sequence[int]) -> list[int]:
        """Blocks that hold the longest stored prefix of `tokens`."""
        return self._walk(tokens)[1]

    def insert(self, tokens: Sequence[int], blocks: Sequence[int]) -> list[int]:
        """Store the full blocks of `tokens` and return the blocks the tree now uses.

        Where the tree already holds a prefix its own blocks win, and the caller should
        switch to them so that the duplicates can be freed.
        """
        node, stored, position = self._walk(tokens)
        end = len(tokens) // self.size * self.size
        if position < end:
            fresh = list(blocks[position // self.size : end // self.size])
            for block in fresh:
                self.pool.keep(block)
            leaf = Node(tuple(tokens[position:end]), fresh, node, self._tick)
            node.children[leaf.tokens[: self.size]] = leaf
            stored = stored + fresh
        return stored

    def evict(self, count: int) -> int:
        """Free up to `count` idle blocks, least recently used leaves first."""
        heap = [(n.last_used, id(n), n) for n in self.nodes() if self._evictable(n)]
        heapq.heapify(heap)
        freed = 0
        while heap and freed < count:
            _, _, node = heapq.heappop(heap)
            while node.blocks and freed < count and self.pool.refs(node.blocks[-1]) == 0:
                self.pool.drop(node.blocks.pop())
                freed += 1
            key = node.tokens[: self.size]
            node.tokens = node.tokens[: len(node.blocks) * self.size]
            parent = node.parent
            if not node.blocks and parent is not None:
                del parent.children[key]
                if self._evictable(parent):
                    heapq.heappush(heap, (parent.last_used, id(parent), parent))
        self.evicted += freed
        return freed

    def _evictable(self, node: Node) -> bool:
        return bool(node.blocks) and not node.children and self.pool.refs(node.blocks[-1]) == 0

    def nodes(self) -> Iterator[Node]:
        stack = list(self.root.children.values())
        while stack:
            node = stack.pop()
            yield node
            stack.extend(node.children.values())
