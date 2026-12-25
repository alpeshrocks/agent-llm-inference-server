"""Reference-counted pages for the key-value cache.

The cache memory is cut into equal blocks, so a request never needs one contiguous
region and two requests can point at the same block (PagedAttention, Kwon et al., 2023).
This module only does the bookkeeping. The tensors belong to the model back end.

A block is in exactly one of three states:

    free    nobody uses it and the prefix cache does not keep it
    idle    nobody uses it, but the prefix cache keeps its contents for later
    in use  at least one running request or one hold points at it
"""

from collections.abc import Iterable


class BlockPool:
    def __init__(self, num_blocks: int, block_size: int) -> None:
        if num_blocks < 1 or block_size < 1:
            raise ValueError("a pool needs at least one block of at least one token")
        self.num_blocks = num_blocks
        self.block_size = block_size
        self._refs = [0] * num_blocks
        self._cached = [False] * num_blocks
        self._free = list(range(num_blocks - 1, -1, -1))
        self._idle = 0

    @property
    def free(self) -> int:
        return len(self._free)

    @property
    def idle(self) -> int:
        return self._idle

    @property
    def in_use(self) -> int:
        return self.num_blocks - self.free - self._idle

    def refs(self, block: int) -> int:
        return self._refs[block]

    def is_cached(self, block: int) -> bool:
        return self._cached[block]

    def blocks_for(self, tokens: int) -> int:
        return -(-tokens // self.block_size)

    def allocate(self, count: int) -> list[int]:
        """Take free blocks with one reference each. The caller must have made room."""
        if count > self.free:
            raise RuntimeError(f"asked for {count} blocks with {self.free} free")
        blocks = [self._free.pop() for _ in range(count)]
        for block in blocks:
            self._refs[block] = 1
        return blocks

    def acquire(self, blocks: Iterable[int]) -> None:
        for block in blocks:
            if self._refs[block] == 0:
                if not self._cached[block]:
                    raise RuntimeError(f"block {block} is free and cannot be shared")
                self._idle -= 1
            self._refs[block] += 1

    def release(self, blocks: Iterable[int]) -> None:
        for block in blocks:
            if self._refs[block] < 1:
                raise RuntimeError(f"block {block} released more often than acquired")
            self._refs[block] -= 1
            if self._refs[block] == 0:
                if self._cached[block]:
                    self._idle += 1
                else:
                    self._free.append(block)

    def keep(self, block: int) -> None:
        """Mark a block as held by the prefix cache, so releasing it does not free it."""
        if self._refs[block] < 1 or self._cached[block]:
            raise RuntimeError(f"block {block} cannot enter the prefix cache now")
        self._cached[block] = True

    def drop(self, block: int) -> None:
        """The prefix cache gives an idle block up; it becomes free."""
        if not self._cached[block] or self._refs[block] != 0:
            raise RuntimeError(f"block {block} is not an idle cached block")
        self._cached[block] = False
        self._idle -= 1
        self._free.append(block)
