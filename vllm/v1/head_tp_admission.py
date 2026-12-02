# SPDX-License-Identifier: Apache-2.0
"""Decode admission. Costs are per full-attention layer."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite
from typing import NamedTuple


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
            "shadow",
            "joint",
        ):
            raise ValueError("unknown head_tp.routing policy")
        self.route_reservations = options.get("route_reservations", True)
        if type(self.route_reservations) is not bool:
            raise ValueError("head_tp.route_reservations must be a boolean")
        self.tokens_per_us = float(options.get("kv_tokens_per_us", 1400))
        self.overhead = float(options.get("split_overhead_us", 32))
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
            and 0 <= self.return_fraction <= 1
            and self.horizon >= 1
            and self.threshold >= 0
            and shard_bytes_per_token > 0
        ):
            raise ValueError("Invalid head_tp load admission cost parameters")
        self.copy_us_per_token = shard_bytes_per_token / (1000 * bandwidth)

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
            if pinned is None:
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

    def distribute(self, loads: list[float], owner: int) -> None:
        loads[owner] += self.dense
        for rank in self.members:
            loads[rank] += self.packed / len(self.members)


class JointRouter:
    """Frontend view of rank demand and this client's unacknowledged arrivals."""

    def __init__(self, world: int, client: int):
        self.client = client
        self.revisions = [-1] * world
        self.snapshots = [RankWork(0, 0, (), -1, -1)] * world
        self.pending: dict[str, tuple[int, tuple[int, ...], int, int]] = {}
        self.by_ticket: dict[int, str] = {}
        self.extra_work = [0.0] * world
        self.extra_pages = [0] * world
        self.extra_leases = [0] * world
        self.next_ticket = 0

    def observe(self, rank, revision, report):
        if revision <= self.revisions[rank]:
            return
        self.revisions[rank] = revision
        work = RankWork(*report)
        self.snapshots[rank] = work
        for client, ticket in work.tickets:
            if (
                client == self.client
                and (rid := self.by_ticket.get(ticket)) is not None
            ):
                self.release(rid)

    def reserve(self, request_id, members, length, pages):
        self.release(request_id)
        self.next_ticket += 1
        self.pending[request_id] = (self.next_ticket, members, length, pages)
        self.by_ticket[self.next_ticket] = request_id
        self._adjust(members, length, pages, 1)
        return self.next_ticket

    def release(self, request_id):
        entry = self.pending.pop(request_id, None)
        if entry is not None:
            ticket, members, length, pages = entry
            del self.by_ticket[ticket]
            self._adjust(members, length, pages, -1)

    def _adjust(self, members, length, pages, sign):
        for rank in members:
            self.extra_work[rank] += sign * length / len(members)
            self.extra_pages[rank] += sign * pages
            self.extra_leases[rank] += sign * (len(members) > 1)

    def view(self):
        loads = self.extra_work.copy()
        available = [n == 0 for n in self.extra_leases]
        free = [
            s.free_pages - self.extra_pages[r] if s.free_pages >= 0 else float("inf")
            for r, s in enumerate(self.snapshots)
        ]
        for owner, work in enumerate(self.snapshots):
            work.distribute(loads, owner)
            for rank in work.members:
                available[rank] = False
        return loads, available, free
