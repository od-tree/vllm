# SPDX-License-Identifier: Apache-2.0
"""Rank-local allocator for the single-KV-head page experiment.

One page ID addresses one head for one token block in every layer of a KV
cache group. The first aligned group is reserved for padding. Operations run
on a single scheduler thread; callers retire GPU readers before releasing IDs.
"""


class HeadPagePool:
    def __init__(self, num_groups: int, num_heads: int):
        if num_groups < 1 or num_heads < 1:
            raise ValueError("num_groups and num_heads must be positive")
        self.num_heads = num_heads
        self.num_pages = num_groups * num_heads
        self._full_mask = (1 << num_heads) - 1
        self._whole = set(range(1, num_groups))
        self._partial: dict[int, int] = {}
        self._requests: dict[str, dict[int, list[int]]] = {}
        self.free_pages = (num_groups - 1) * num_heads

    @property
    def contiguous_groups(self) -> int:
        return len(self._whole)

    def _take_one(self) -> int:
        if self._partial:
            group = next(iter(self._partial))
            mask = self._partial[group]
        else:
            group = self._whole.pop()
            mask = self._full_mask
        bit = mask & -mask
        if mask == bit:
            self._partial.pop(group, None)
        else:
            self._partial[group] = mask ^ bit
        return group * self.num_heads + bit.bit_length() - 1

    def reserve(self, request: str, blocks: int, heads: tuple[int, ...] | None = None):
        """Ensure capacity through logical block count, atomically on exhaustion.

        On growth, omitted heads mean the request's currently resident heads.
        A new full-head block preferentially takes an aligned physical group.
        """
        current = self._requests.get(request)
        if heads is None:
            heads = (
                tuple(current) if current is not None else tuple(range(self.num_heads))
            )
        if (
            not heads
            or tuple(sorted(set(heads))) != heads
            or not (0 <= heads[0] <= heads[-1] < self.num_heads)
        ):
            raise ValueError("expected distinct head IDs in ascending order")
        if current is not None and tuple(current) != heads:
            raise ValueError("reserve cannot replace resident heads")
        if blocks < 0:
            raise ValueError("negative block count")
        old = len(current[heads[0]]) if current is not None else 0
        new = max(0, blocks - old)
        if new * len(heads) > self.free_pages:
            raise MemoryError("insufficient free head pages")
        if current is None:
            current = {h: [] for h in heads}
            self._requests[request] = current
        for _ in range(new):
            if len(heads) == self.num_heads and self._whole:
                base = self._whole.pop() * self.num_heads
                for h in heads:
                    current[h].append(base + h)
            else:
                for h in heads:
                    current[h].append(self._take_one())
        self.free_pages -= new * len(heads)

    def page_table(self, request: str) -> dict[int, tuple[int, ...]]:
        """Snapshot indexed by global KV head, then chronological token block."""
        return {h: tuple(ids) for h, ids in self._requests[request].items()}

    def dense_blocks(self, request: str) -> tuple[int, ...] | None:
        table = self._requests[request]
        if len(table) != self.num_heads:
            return None
        groups = []
        for ids in zip(*table.values(), strict=True):
            base = ids[0]
            if base % self.num_heads or any(p != base + h for h, p in enumerate(ids)):
                return None
            groups.append(base // self.num_heads)
        return tuple(groups)

    def release(self, request: str, heads: tuple[int, ...] | None = None):
        table = self._requests[request]
        heads = tuple(table) if heads is None else heads
        if len(set(heads)) != len(heads) or any(h not in table for h in heads):
            raise ValueError("cannot release an unowned head")
        for h in heads:
            pages = table.pop(h)
            for p in pages:
                group, slot = divmod(p, self.num_heads)
                mask = self._partial.get(group, 0) | (1 << slot)
                if mask == self._full_mask:
                    self._partial.pop(group, None)
                    self._whole.add(group)
                else:
                    self._partial[group] = mask
            self.free_pages += len(pages)
        if not table:
            del self._requests[request]
