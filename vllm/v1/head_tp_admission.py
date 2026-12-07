# SPDX-License-Identifier: Apache-2.0
"""Decode admission. Costs are per full-attention layer."""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from math import isfinite
from typing import NamedTuple


def packed_request_limit(options):
    limit = options.get("max_packed_requests", 1)
    if type(limit) is not int or limit < 1:
        raise ValueError("head_tp.max_packed_requests must be a positive integer")
    return limit


def supported_tp_sizes(
    world_size: int, kv_heads: int, configured=None
) -> tuple[int, ...]:
    """Each shard must own an integral, nonempty range of KV heads."""
    valid = tuple(
        w for w in range(2, min(world_size, kv_heads) + 1) if kv_heads % w == 0
    )
    if not valid:
        raise ValueError("no Head-TP width divides the KV heads and fits the DP world")
    if configured is None:
        return valid
    if (
        not isinstance(configured, (list, tuple))
        or not configured
        or any(type(w) is not int or w not in valid for w in configured)
    ):
        raise ValueError(f"head_tp.tp_sizes must contain widths from {valid}")
    return tuple(sorted(set(configured)))


def configured_head_splits(options, kv_heads, widths):
    """Opt-in unequal TP2 layouts, with counts in owner/helper order."""
    layouts = options.get("head_splits", [])
    if not isinstance(layouts, (list, tuple)):
        raise ValueError("head_tp.head_splits must be a list of head-count pairs")
    result = []
    for counts in layouts:
        if (
            not isinstance(counts, (list, tuple))
            or len(counts) != 2
            or 2 not in widths
            or any(type(n) is not int or n < 1 for n in counts)
            or sum(counts) != kv_heads
        ):
            raise ValueError(
                "TP2 head counts must be positive and sum to the model KV head count"
            )
        if counts[0] != counts[1] and tuple(counts) not in result:
            result.append(tuple(counts))
    auto = options.get("auto_head_split", False)
    if type(auto) is not bool or (auto and not result):
        raise ValueError("auto_head_split requires configured unequal head_splits")
    return tuple(result)


def shard_pages(tokens, block, counts):
    """One physical page holds H independent single-head token blocks."""
    logical = (tokens + block - 1) // block
    total = sum(counts)
    return tuple((logical * n + total - 1) // total for n in counts)


@dataclass(frozen=True)
class AdmissionRow:
    req_id: str
    length: int
    history: int
    remaining: int
    eligible: bool


class LoadAdmission:
    def __init__(self, options, shard_bytes_per_token: int):
        # Initial H100/BF16 estimates. Calibrate the full-graph overhead for
        # the selected tile policy before using this model on another platform.
        self.routing = options.get("routing", "joint")
        if self.routing not in (
            "owner_first",
            "weighted_owner_first",
            "legacy_owner_first",
            "shadow",
            "joint",
        ):
            raise ValueError("unknown head_tp.routing policy")
        self.route_reservations = options.get("route_reservations", True)
        if type(self.route_reservations) is not bool:
            raise ValueError("head_tp.route_reservations must be a boolean")
        self.tokens_per_us = float(options.get("kv_tokens_per_us", 1400))
        self.overhead = float(options.get("split_overhead_us", 32))
        self.asymmetric_extra_us = float(options.get("asymmetric_extra_us", 0))
        bandwidth = float(options.get("migration_gbps", 8))
        self.return_fraction = float(options.get("return_fraction", 0.0))
        self.horizon = int(options.get("horizon", 64))
        self.threshold = int(options.get("min_context", 0))
        if not (
            isfinite(self.tokens_per_us)
            and self.tokens_per_us > 0
            and isfinite(bandwidth)
            and bandwidth > 0
            and isfinite(self.overhead)
            and self.overhead >= 0
            and isfinite(self.asymmetric_extra_us)
            and self.asymmetric_extra_us >= 0
            and 0 <= self.return_fraction <= 1
            and self.horizon >= 1
            and self.threshold >= 0
            and shard_bytes_per_token > 0
        ):
            raise ValueError("Invalid head_tp load admission cost parameters")
        self.copy_us_per_token = shard_bytes_per_token / (1000 * bandwidth)

    @property
    def uses_shard_load(self) -> bool:
        return self.routing not in ("legacy_owner_first", "shadow")

    def select_group(
        self,
        loads,
        owner,
        length,
        sizes,
        *,
        available,
        free_pages=None,
        token_budget=0,
        block_size=1,
        required=False,
    ):
        """Pick an owner-first group by predicted work and available pages."""
        if not available[owner]:
            return ()
        best, best_cost = (
            (),
            float("inf")
            if required
            else max(
                load + (length if rank == owner else 0)
                for rank, load in enumerate(loads)
            ),
        )
        for width in sizes:
            pages = (token_budget + width * block_size - 1) // (width * block_size)
            eligible = sorted(
                (
                    rank
                    for rank in range(len(loads))
                    if available[rank]
                    and (free_pages is None or free_pages[rank] >= pages)
                ),
                key=lambda rank: (loads[rank], rank),
            )
            if owner not in eligible or len(eligible) < width:
                continue
            helpers = [rank for rank in eligible if rank != owner][: width - 1]
            members = (owner, *helpers)
            critical = max(
                load + (length / width if rank in members else 0)
                for rank, load in enumerate(loads)
            )
            cost = critical + (width - 1) * self.overhead * self.tokens_per_us
            if cost < best_cost and (required or length >= self.threshold):
                best, best_cost = members, cost
        return best

    def joint_group(
        self,
        loads,
        length,
        sizes,
        *,
        pinned,
        owner_order,
        available,
        free_pages,
        capacity,
        token_budget,
        block_size,
        required=False,
        preferred=(),
    ):
        """For each width, take the lightest feasible members, then compare widths."""
        order = {rank: i for i, rank in enumerate(owner_order)}
        best, best_key = (), (float("inf"), 0)
        for width in sizes:
            if width > 1 and not required and length < self.threshold:
                continue
            pages = (token_budget + width * block_size - 1) // (width * block_size)
            eligible = sorted(
                (
                    r
                    for r in owner_order
                    if (width == 1 or available[r])
                    and (capacity[r] < 0 or capacity[r] >= pages)
                    and free_pages[r] >= pages
                ),
                key=lambda r: (loads[r], r not in preferred, order[r]),
            )
            if len(eligible) < width or (pinned is not None and pinned not in eligible):
                continue
            if width == 1:
                owner = (
                    pinned
                    if pinned is not None
                    else min(eligible, key=order.__getitem__)
                )
                group = [owner]
            elif pinned is None:
                group = eligible[:width]
                owner = min(group, key=order.__getitem__)
            else:
                owner = pinned
                group = [owner] + [r for r in eligible if r != owner][: width - 1]
            peak = max(
                load + (length / width if r in group else 0)
                for r, load in enumerate(loads)
            )
            key = (peak + (width - 1) * self.tokens_per_us * self.overhead, width)
            if key < best_key:
                best_key = key
                best = (owner, *(r for r in group if r != owner))
        return best

    def head_placement(
        self,
        loads,
        length,
        sizes,
        *,
        layouts,
        forced,
        pinned,
        owner_order,
        available,
        free_pages,
        capacity,
        token_budget,
        block_size,
        required=False,
        preferred=(),
    ):
        """Compare layouts after choosing the first feasible DP owner per group."""
        members = ()
        if not forced or len(set(forced)) == 1:
            members = self.joint_group(
                loads,
                length,
                sizes,
                pinned=pinned,
                owner_order=owner_order,
                available=available,
                free_pages=free_pages,
                capacity=capacity,
                token_budget=token_budget,
                block_size=block_size,
                required=required,
                preferred=preferred,
            )
        best = (members, ())
        if (
            (not layouts and not forced)
            or 2 not in sizes
            or (not required and length < self.threshold)
        ):
            return best
        cost = float("inf")
        if members:
            cost = (
                max(
                    b + (length / len(members) if r in members else 0)
                    for r, b in enumerate(loads)
                )
                + (len(members) - 1) * self.tokens_per_us * self.overhead
            )
        unequal = [
            (
                tuple(counts),
                shard_pages(token_budget, block_size, counts),
                length * counts[0] / sum(counts),
                length * counts[1] / sum(counts),
            )
            for counts in ((forced,) if forced else layouts)
            if len(set(counts)) > 1
        ]
        if not unequal:
            return best
        background_peak = max(loads)
        overhead = self.tokens_per_us * (self.overhead + self.asymmetric_extra_us)
        ranks = [r for r in owner_order if available[r]]
        if pinned is None:
            pairs = combinations(ranks, 2)
        elif available[pinned]:
            pairs = (
                (pinned, r)
                for r in sorted(ranks, key=lambda r: r not in preferred)
                if r != pinned
            )
        else:
            return best

        for first, second in pairs:
            orientations = ((first, second),)
            if pinned is None:
                orientations += ((second, first),)
            for owner, helper in orientations:
                feasible = False
                for counts, pages, owner_work, helper_work in unequal:
                    if any(
                        free_pages[r] < n or 0 <= capacity[r] < n
                        for r, n in zip((owner, helper), pages, strict=True)
                    ):
                        continue
                    feasible = True
                    peak = max(
                        background_peak,
                        loads[owner] + owner_work,
                        loads[helper] + helper_work,
                    )
                    candidate = peak + overhead
                    if candidate < cost:
                        cost, best = candidate, ((owner, helper), counts)
                if feasible:
                    break
        return best

    def suggest(self, contexts, owner, length, remaining):
        # Only aggregate background work is needed for an arriving prompt.
        batches = [[AdmissionRow("", total, 0, 0, False)] for total in contexts]
        batches[owner].append(AdmissionRow("new", length, 0, remaining, True))
        return self.choose(batches, [None, None]) is not None

    def choose(
        self, batches: Sequence[Sequence[AdmissionRow]], residents: Sequence[str | None]
    ) -> tuple[int, str] | None:
        """Choose local, keep, or split one row using identical rank snapshots."""
        loads = [sum(row.length for row in rows) for rows in batches]
        dense = max(loads)
        exit_cost = sum(
            row.history * self.copy_us_per_token
            for rank, rows in enumerate(batches)
            for row in rows
            if row.req_id == residents[rank]
        )
        best = None
        best_score = -exit_cost  # immediately restore all resident requests
        for rank, rows in enumerate(batches):
            for row in rows:
                if (
                    not row.eligible
                    or row.length < self.threshold
                    or row.remaining <= 0
                ):
                    continue
                shard = row.length / 2
                critical = max(loads[rank] - shard, loads[1 - rank] + shard)
                saving = (dense - critical) / self.tokens_per_us - self.overhead
                steps = min(self.horizon, row.remaining)
                copy = row.history * self.copy_us_per_token
                keep = row.req_id == residents[rank]
                transition = exit_cost + (-copy if keep else copy)
                future_return = (
                    self.return_fraction * (row.length + steps) * self.copy_us_per_token
                )
                score = steps * saving - transition - future_return
                if score > best_score:
                    best_score, best = score, (rank, row.req_id)
        return best


class RankWork(NamedTuple):
    """Owner-reported demand in full-head token equivalents (one packed lease/owner)."""

    dense: int
    packed: int
    members: tuple[int, ...]
    free_pages: int
    capacity: int
    tickets: tuple[tuple[int, int], ...] = ()

    head_counts: tuple[int, ...] = ()

    other_shards: tuple[tuple[int, tuple[int, ...], tuple[int, ...]], ...] = ()

    block_size: int = 0

    def shards(self):
        if self.members:
            yield self.packed, self.members, self.head_counts
        yield from self.other_shards

    def distribute(self, loads: list[float], owner: int) -> None:
        loads[owner] += self.dense
        for length, members, counts in self.shards():
            weights = counts or (1,) * len(members)
            total = sum(weights)
            for rank, n in zip(members, weights, strict=True):
                loads[rank] += length * n / total


class JointRouter:
    """Frontend view of rank demand and this client's unacknowledged arrivals."""

    def __init__(self, world: int, client: int, max_packed_requests: int = 1):
        self.max_packed_requests = max_packed_requests
        self.client = client
        self.revisions = [-1] * world
        self.snapshots = [RankWork(0, 0, (), -1, -1)] * world
        self.pending: dict[
            str,
            tuple[int, tuple[int, ...], int, tuple[int, ...], tuple[int, ...], int],
        ] = {}
        self.by_ticket: dict[int, str] = {}
        self.extra_work = [0.0] * world
        self.extra_pages = [0] * world
        self.extra_leases = [0] * world
        self.next_ticket = 0
        self.block_size = 0

    def observe(self, rank, revision, report):
        if revision <= self.revisions[rank]:
            return
        self.revisions[rank] = revision
        work = RankWork(*report)
        if work.block_size and not self.block_size:
            self.block_size = work.block_size
            for rid, entry in self.pending.items():
                ticket, members, length, pages, counts, budget = entry
                if budget:
                    actual_pages = shard_pages(budget, self.block_size, counts)
                    for rank, old, new in zip(
                        members, pages, actual_pages, strict=True
                    ):
                        self.extra_pages[rank] += new - old
                    self.pending[rid] = (
                        ticket,
                        members,
                        length,
                        actual_pages,
                        counts,
                        budget,
                    )
        self.snapshots[rank] = work
        for client, ticket in work.tickets:
            if (
                client == self.client
                and (rid := self.by_ticket.get(ticket)) is not None
            ):
                self.release(rid)

    def reserve(self, request_id, members, length, pages, counts=(), *, token_budget=0):
        counts = counts or (1,) * len(members)
        pages = (pages,) * len(members) if isinstance(pages, int) else pages
        self.release(request_id)
        self.next_ticket += 1
        self.pending[request_id] = (
            self.next_ticket,
            members,
            length,
            pages,
            counts,
            token_budget,
        )
        self.by_ticket[self.next_ticket] = request_id
        self._adjust(members, length, pages, counts, 1)
        return self.next_ticket

    def release(self, request_id):
        entry = self.pending.pop(request_id, None)
        if entry is not None:
            ticket, members, length, pages, counts, _ = entry
            del self.by_ticket[ticket]
            self._adjust(members, length, pages, counts, -1)

    def _adjust(self, members, length, pages, counts, sign):
        for rank, n, reserved in zip(members, counts, pages, strict=True):
            self.extra_work[rank] += sign * length * n / sum(counts)
            self.extra_pages[rank] += sign * reserved
            self.extra_leases[rank] += sign * (len(members) > 1)

    def view(self):
        loads = self.extra_work.copy()
        occupancy = self.extra_leases.copy()
        free = [
            s.free_pages - self.extra_pages[r] if s.free_pages >= 0 else float("inf")
            for r, s in enumerate(self.snapshots)
        ]
        for owner, work in enumerate(self.snapshots):
            work.distribute(loads, owner)
            for _, members, _ in work.shards():
                for rank in members:
                    occupancy[rank] += 1
        return loads, [n < self.max_packed_requests for n in occupancy], free

    def place_request(
        self,
        policy: LoadAdmission,
        length: int,
        widths: tuple[int, ...],
        *,
        pinned: int | None,
        owner_order: Sequence[int],
        layouts: tuple[tuple[int, ...], ...],
        forced: tuple[int, ...],
        token_budget: int,
        block_size: int,
        required: bool,
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Choose the owner and layout from the same placement snapshot."""
        loads, available, free = self.view()
        capacity = [work.capacity for work in self.snapshots]
        members, counts = policy.head_placement(
            loads,
            length,
            widths,
            layouts=layouts,
            forced=forced,
            pinned=pinned,
            owner_order=owner_order,
            available=available,
            free_pages=free,
            capacity=capacity,
            token_budget=token_budget,
            block_size=block_size,
            required=required,
        )
        if members:
            return members, counts
        if pinned is not None or policy.routing not in ("joint", "shadow"):
            return (pinned if pinned is not None else owner_order[0],), ()

        # If all options are temporarily blocked, prefer an owner that can
        # eventually serve the whole request without a lease.
        local_pages = (token_budget + block_size - 1) // block_size
        if not required and 1 in widths:
            local = [
                r for r in owner_order if capacity[r] < 0 or capacity[r] >= local_pages
            ]
            if local:
                owner = min(
                    local, key=lambda r: (max(0, local_pages - free[r]), loads[r])
                )
                return (owner,), ()

        # A forced or capacity-mandated split can wait at a viable owner.
        # No helper is tentatively charged until there is an executable plan.
        members, _ = policy.head_placement(
            loads,
            length,
            tuple(w for w in widths if w > 1),
            layouts=layouts,
            forced=forced,
            pinned=None,
            owner_order=owner_order,
            available=[True] * len(loads),
            free_pages=[float("inf")] * len(loads),
            capacity=capacity,
            token_budget=token_budget,
            block_size=block_size,
            required=True,
        )
        return (members[0] if members else owner_order[0],), ()
