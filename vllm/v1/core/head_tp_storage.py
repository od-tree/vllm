# SPDX-License-Identifier: Apache-2.0
"""Coordinate physical head-sharded KV leases before a DP scheduling epoch."""

import json
from dataclasses import dataclass, field
from typing import NamedTuple

import torch
import torch.distributed as dist

from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1 import head_tp_profile as profile
from vllm.v1.head_tp import (
    DecodeRow,
    make_decode_policy,
    packed_attention_group,
)
from vllm.v1.head_tp_admission import (
    AdmissionRow,
    LoadAdmission,
    RankWork,
    configured_head_splits,
    shard_pages,
    supported_tp_sizes,
)
from vllm.v1.head_tp_config import HeadTPConfig
from vllm.v1.head_tp_layout import LayoutAction, LayoutChange
from vllm.v1.kv_cache_interface import AttentionSpec, iter_layer_specs
from vllm.v1.request import RequestStatus

logger = init_logger(__name__)


@dataclass
class Lease:
    request: str | None = None
    blocks: list = field(default_factory=list)
    budget: int = 0
    members: tuple[int, ...] = ()
    head_counts: tuple[int, ...] = ()
    member_pages: tuple[int, ...] = ()
    slot: int = -1


class AdmissionOffer(NamedTuple):
    request_id: str
    token_budget: int
    required: bool
    length: int
    width: int | None
    preferred: tuple[int, ...]
    forced_heads: tuple[int, ...]
    proposed_heads: tuple[int, ...]


class AdmissionSnapshot(NamedTuple):
    live_slots: list[bool]
    offers: list[AdmissionOffer]
    free_pages: int
    work: RankWork | int


def prefill_candidates(running, front):
    """Keep decode rows out of selection, but restore a preempted packed owner."""
    candidates = [
        req
        for req in running
        if not req.num_output_tokens and req.num_computed_tokens < req.num_prompt_tokens
    ]
    if front is not None and (
        not front.num_output_tokens or front.head_tp_repack_on_resume
    ):
        candidates.append(front)
    return candidates


class PackedKVCoordinator:
    """Own physical leases and publish rank-local block IDs to workers."""

    def __init__(self, engine, options: HeadTPConfig):
        self.engine = engine
        self.rank = engine.dp_rank
        self.manager = engine.scheduler.kv_cache_manager
        self.pool = self.manager.block_pool
        self.group = engine.dp_group
        groups = self.manager.kv_cache_config.kv_cache_groups
        group_id = packed_attention_group(self.manager.kv_cache_config)
        self.manager.packed_group_id = group_id
        self.local = self.manager.coordinator.single_type_managers[group_id]
        self.block = self.local.block_size
        # A lease can outlive several scheduling steps. Leave room for the
        # owner's native recurrent states, including checkpoint rotation.
        state_blocks = 0
        for i, group in enumerate(groups):
            if i != group_id:
                spec = next(iter(iter_layer_specs(group.kv_cache_spec)))
                state_blocks += cdiv(
                    spec.max_memory_usage_bytes(engine.vllm_config),
                    spec.page_size_bytes,
                )
        self.slot_limit = options.max_packed_requests
        # Only packed leases bypass normal page admission. Native requests
        # already allocate and account for their state in the shared pool.
        self.state_reserve = state_blocks * self.slot_limit
        self.manager.head_tp_dense_limit = max(
            0, self.pool.num_gpu_blocks - 1 - state_blocks
        ) * self.block
        self.limit = options.context_limit(self.manager.max_model_len)
        if self.limit < 1 or (
            self.limit < self.manager.max_model_len
            and self.manager.head_tp_dense_limit < self.manager.max_model_len
        ):
            raise ValueError(
                "max_context or dense KV capacity must cover max_model_len"
            )
        self.policy = make_decode_policy(options)
        self.admission = options.admission
        self.load_report_interval_s = options.load_report_interval_s
        self.world_size = engine.dp_size
        if self.admission == "load":
            spec = next(iter(iter_layer_specs(self.local.kv_cache_spec)))
            assert isinstance(spec, AttentionSpec)
            shard_bytes = (
                (spec.num_kv_heads // 2)
                * (spec.head_size + spec.head_size_v)
                * spec.dtype.itemsize
            )
            self.cost_model = LoadAdmission(options.costs, shard_bytes)
            self.tp_sizes = supported_tp_sizes(
                self.world_size, spec.num_kv_heads, options.tp_sizes
            )
        self.frontend = (
            engine.publish_dp_lb_stats
            and options.allows_frontend(engine.vllm_config.parallel_config)
        )
        if len(groups) > 1 and not self.frontend:
            raise ValueError("Hybrid Head-TP requires internal DP load admission")
        if options.head_splits and not self.frontend:
            raise ValueError("asymmetric heads require internal load admission")
        if self.frontend:
            self.head_splits = configured_head_splits(
                options, spec.num_kv_heads, self.tp_sizes
            )
            self.auto_head_split = (
                options.auto_head_split and self.cost_model.routing != "shadow"
            )
            self.manager.head_tp_offers = {}
        if self.world_size > 2 and not self.frontend:
            raise ValueError("multi-rank Head-TP requires internal DP load admission")
        if self.slot_limit > 1 and not self.frontend:
            raise ValueError("batched head shards require internal load admission")
        self.leases = [Lease() for _ in range(self.world_size * self.slot_limit)]
        self.lease_generations = [0] * len(self.leases)
        self.step = 0
        self.local_fallbacks: set[str] = set()

    def _owned_slots(self):
        start = self.rank * self.slot_limit
        return range(start, start + self.slot_limit)

    def _has_live_owner(self, slot):
        request = self.engine.scheduler.requests.get(self.leases[slot].request)
        return (
            request is not None
            and not request.is_finished()
            and request.status != RequestStatus.PREEMPTED
        )

    def route_work(self, *, include_tickets=True):
        """Demand attributable to this owner at the next full decode batch."""
        sched = self.engine.scheduler
        owned = {
            self.leases[i].request: self.leases[i]
            for i in self._owned_slots()
            if self.leases[i].request is not None
        }
        dense = 0
        tickets = []
        for req in sched.running:
            if req.request_id in owned:
                continue
            dense += max(req.num_computed_tokens, req.num_prompt_tokens)
            if include_tickets and req.head_tp_ticket:
                tickets.append((req.client_index, req.head_tp_ticket))
        # A rejected optional request may still be queued for local prefill.
        # Report its new owner-only demand so it stops occupying a tentative
        # helper on the frontend even before the first local batch runs.
        for rid in tuple(self.local_fallbacks):
            req = sched.requests.get(rid)
            if (
                req is None
                or req.is_finished()
                or req.status in (RequestStatus.RUNNING, RequestStatus.PREEMPTED)
                or rid in owned
            ):
                self.local_fallbacks.discard(rid)
            else:
                dense += max(req.num_computed_tokens, req.num_prompt_tokens)
                if include_tickets and req.head_tp_ticket:
                    tickets.append((req.client_index, req.head_tp_ticket))
        shards = []
        for rid, lease in owned.items():
            req = sched.requests.get(rid)
            live = (
                req is not None
                and not req.is_finished()
                and req.status != RequestStatus.PREEMPTED
            )
            shards.append(
                (
                    max(req.num_computed_tokens, req.num_prompt_tokens) if live else 0,
                    lease.members,
                    lease.head_counts,
                )
            )
            if include_tickets and live and req.head_tp_ticket:
                tickets.append((req.client_index, req.head_tp_ticket))
        packed, members, head_counts = shards[0] if shards else (0, (), ())
        return RankWork(
            dense,
            packed,
            members,
            max(0, self.pool.get_num_free_blocks() - self.state_reserve),
            max(0, self.pool.num_gpu_blocks - 1 - self.state_reserve),
            tuple(tickets),
            head_counts,
            tuple(shards[1:]),
            block_size=self.block,
        )

    def admission_event(self):
        released = any(
            self.leases[i].request is not None and not self._has_live_owner(i)
            for i in self._owned_slots()
        )
        return torch.tensor(
            int(released or bool(self.manager.head_tp_offers)), dtype=torch.int32
        )

    def confirm_offers(self):
        """All engines arbitrate the same offers at a native DP wave boundary."""
        sched = self.engine.scheduler
        pending = self.manager.head_tp_offers
        assert pending is not None
        candidates = []
        for req_id in list(pending):
            req = sched.requests.get(req_id)
            if req is None or req.status not in (
                RequestStatus.WAITING,
                RequestStatus.PREEMPTED,
            ):
                del pending[req_id]
                continue
            required = self.manager.requires_packed_kv(req)
            bound = (
                self.manager.max_model_len
                if req.resumable
                else min(
                    self.manager.max_model_len, req.num_prompt_tokens + req.max_tokens
                )
            )
            candidate = AdmissionOffer(
                req_id,
                bound,
                required,
                req.num_prompt_tokens,
                (req.sampling_params.extra_args or {}).get("head_tp_size")
                if req.sampling_params
                else None,
                req.head_tp_members,
                tuple((req.sampling_params.extra_args or {}).get("head_tp_heads", ()))
                if req.sampling_params
                else (),
                req.head_tp_head_counts,
            )
            candidates.append(candidate)
        candidates.sort(key=lambda offer: (not offer.required, -offer.length))
        offers = candidates[: self.slot_limit]
        selected = {offer.request_id for offer in offers}
        # Pass unselected optional prefills back to native scheduling immediately.
        # Mandatory ones remain queued until capacity and a lease are available.
        for req_id in list(pending):
            req = sched.requests[req_id]
            if (req_id not in selected) and not self.manager.requires_packed_kv(req):
                req.head_tp_proposed = False
                if req.head_tp_ticket:
                    self.local_fallbacks.add(req_id)
                del pending[req_id]

        weighted = self.cost_model.uses_shard_load or self.auto_head_split
        context = (
            self.route_work(include_tickets=False)
            if weighted
            else sum(
                max(r.num_prompt_tokens, r.num_computed_tokens) for r in sched.running
            )
        )
        reports = self.gather(
            AdmissionSnapshot(
                [self._has_live_owner(i) for i in self._owned_slots()],
                offers,
                self.pool.get_num_free_blocks() - self.state_reserve,
                context,
            )
        )
        states = [
            AdmissionSnapshot(
                live, [AdmissionOffer(*offer) for offer in offers], free, work
            )
            for live, offers, free, work in reports
        ]
        free = [state.free_pages for state in states]
        if weighted:
            loads = [0.0] * self.world_size
            for owner, state in enumerate(states):
                RankWork(*state.work).distribute(loads, owner)
        else:
            loads = [state.work for state in states]
        for slot, lease in enumerate(self.leases):
            owner, local_slot = divmod(slot, self.slot_limit)
            if lease.request is not None and not states[owner].live_slots[local_slot]:
                self._publish("drop", owner, lease, [], 0)
                self.pool.free_blocks(lease.blocks)
                for rank, pages in zip(lease.members, lease.member_pages, strict=True):
                    free[rank] += pages
                self.leases[slot] = Lease()
                if owner == self.rank:
                    if self.slot_limit > 1:
                        del self.manager.packed_slots[lease.request]
                    else:
                        self.manager.packed_request = None
                        self.manager.packed_capacity = 0

        offers = [
            (owner, offer)
            for owner, state in enumerate(states)
            for offer in state.offers
        ]
        for owner, (
            req_id,
            bound,
            required,
            length,
            width,
            preferred,
            forced,
            proposed_counts,
        ) in sorted(
            offers, key=lambda item: (not item[1].required, -item[1].length, item[0])
        ):
            if owner == self.rank and not required:
                pending.pop(req_id, None)
                local_request = sched.requests[req_id]
                local_request.head_tp_proposed = False
                if local_request.head_tp_ticket:
                    self.local_fallbacks.add(req_id)
            start = owner * self.slot_limit
            slot = next(
                (
                    i
                    for i in range(start, start + self.slot_limit)
                    if self.leases[i].request is None
                ),
                None,
            )
            if slot is None:
                if weighted and not required:
                    loads[owner] += length
                continue
            counts = ()
            width = width or (len(forced) if forced else None)
            use_layout_planner = weighted or bool(forced) or self.auto_head_split
            occupancy = [0] * self.world_size
            for lease in self.leases:
                for r in lease.members:
                    occupancy[r] += 1
            occupied = {r for r, n in enumerate(occupancy) if n >= self.slot_limit}
            members = ()
            if self.cost_model.routing == "joint" and len(preferred) > 1:
                # The frontend already compared this layout against local
                # execution on every eligible owner. Only recheck resources.
                proposed_pages = shard_pages(
                    bound, self.block, proposed_counts or (1,) * len(preferred)
                )
                if all(
                    r not in occupied and free[r] >= n
                    for r, n in zip(preferred, proposed_pages, strict=True)
                ):
                    members, counts = tuple(preferred), tuple(proposed_counts)
            if not members and use_layout_planner:
                # The two-rank executor can carry reciprocal mandatory leases.
                reciprocal = (
                    required
                    and self.world_size == 2
                    and self.slot_limit == 1
                    and len(set(forced)) <= 1
                    and not any(lease.head_counts for lease in self.leases)
                )
                available = [
                    r not in occupied or reciprocal for r in range(self.world_size)
                ]
                widths = (width,) if width else self.tp_sizes
                members, counts = self.cost_model.head_placement(
                    loads,
                    length,
                    widths if required else (1, *widths),
                    layouts=self.head_splits
                    if self.auto_head_split and not (occupied and reciprocal)
                    else (),
                    forced=tuple(forced),
                    pinned=owner,
                    owner_order=range(self.world_size),
                    available=available,
                    free_pages=free,
                    capacity=[-1] * self.world_size,
                    token_budget=bound,
                    block_size=self.block,
                    required=required,
                    preferred=preferred,
                )
                if len(members) < 2:
                    if not required:
                        loads[owner] += length
                    continue
            elif not members and self.world_size == 2 and self.slot_limit == 1:
                members = (owner, 1 - owner)
                if any(lease.head_counts for lease in self.leases):
                    continue
                if not required and any(
                    lease.request is not None for lease in self.leases
                ):
                    continue
            elif not members:
                members = self.cost_model.select_group(
                    loads,
                    owner,
                    length,
                    (width,) if width else self.tp_sizes,
                    available=[r not in occupied for r in range(self.world_size)],
                    free_pages=free,
                    token_budget=bound,
                    block_size=self.block,
                    required=required,
                )
                if not members:
                    continue
            weights = counts or (1,) * len(members)
            pages = shard_pages(bound, self.block, weights)
            if any(free[r] < n for r, n in zip(members, pages, strict=True)):
                continue
            local_pages = pages[members.index(self.rank)] if self.rank in members else 0
            blocks = self.pool.get_new_blocks(local_pages) if local_pages else []
            lease = Lease(req_id, blocks, local_pages, members, counts, pages, slot)
            self._publish("pack", owner, lease, [], 0)
            self.leases[slot] = lease
            if owner == self.rank:
                self.local_fallbacks.discard(req_id)
                if required:
                    pending.pop(req_id, None)
                    sched.requests[req_id].head_tp_proposed = False
                capacity = (
                    cdiv(bound, self.block) * self.block
                    if counts
                    else pages[0] * len(members) * self.block
                )
                if self.slot_limit > 1:
                    self.manager.packed_slots[req_id] = (slot - start, capacity)
                else:
                    self.manager.packed_request = req_id
                    self.manager.packed_capacity = capacity
                sched.requests[req_id].head_tp_repack_on_resume = True
                logger.info(
                    "Head-TP prefill admitted owner=%d helper=%d mandatory=%s "
                    "pages=%d members=%s head_counts=%s member_pages=%s",
                    owner,
                    members[1],
                    required,
                    local_pages,
                    members,
                    counts,
                    pages,
                )
            for rank, n, reserved in zip(members, weights, pages, strict=True):
                free[rank] -= reserved
                if weighted:
                    loads[rank] += length * n / sum(weights)

    def gather(self, value):
        # The engine's stateless Gloo group need not be in c10d's global registry.
        stamp = profile.start()
        raw = json.dumps(value).encode()
        n = torch.tensor([len(raw)], dtype=torch.int64)
        sizes = [torch.empty_like(n) for _ in range(self.world_size)]
        stamp = profile.finish("encode", self.rank, stamp)
        dist.all_gather(sizes, n, group=self.group)
        stamp = profile.finish("gather_sizes", self.rank, stamp)
        buf = torch.zeros(max(int(s.item()) for s in sizes), dtype=torch.uint8)
        buf[: len(raw)] = torch.tensor(list(raw), dtype=torch.uint8)
        parts = [torch.empty_like(buf) for _ in sizes]
        stamp = profile.finish("pack_payload", self.rank, stamp)
        dist.all_gather(parts, buf, group=self.group)
        stamp = profile.finish("gather_payload", self.rank, stamp)
        result = [
            json.loads(bytes(p[: int(s.item())].tolist())) for p, s in zip(parts, sizes)
        ]

        profile.finish("unpack_payload", self.rank, stamp)
        return result

    def advance(self):
        sched = self.engine.scheduler
        requests = sched.requests
        self.step += 1
        old = self.leases[self.rank].request
        prior = requests.get(old)
        if prior is not None and (
            prior.is_finished() or prior.status == RequestStatus.PREEMPTED
        ):
            prior = None
        # A waiting request that cannot be scheduled yet must not strand KV
        # on both workers while the head of the waiting queue needs memory.
        front = sched.waiting.peek_request() if sched.waiting else None
        if front is not None and front.status not in (
            RequestStatus.WAITING,
            RequestStatus.PREEMPTED,
        ):
            front = None
        prefill = prefill_candidates(sched.running, front)

        def describe(r):
            if r is None:
                return None
            end = min(
                self.manager.max_model_len,
                r.num_tokens + r.num_output_placeholders,
                r.num_computed_tokens + sched.scheduler_config.max_num_batched_tokens,
            )
            bound = min(
                self.manager.max_model_len, max(end, r.num_prompt_tokens + r.max_tokens)
            )
            return (
                r.request_id,
                r.num_computed_tokens,
                end,
                cdiv(bound, 2 * self.block),
            )

        pinned = prior is not None and (
            prior.num_output_tokens > 0
            or prior.num_computed_tokens > 0
            or prior is front
        )
        lease = self.leases[self.rank]
        prior_info = describe(prior)
        maintenance = old is not None and (
            not pinned
            or prior_info[2] > len(lease.blocks) * 2 * self.block
            or prior_info[3] > lease.budget
        )
        # All engines vote in the same order, including an idle helper.
        # Normal decode sends no candidate lists and never calls the policy.
        consider = bool(prefill) and not pinned
        if self.admission == "local":
            consider = consider and any(
                self.manager.requires_packed_kv(r) for r in prefill
            )
        flags = torch.tensor([consider, maintenance], dtype=torch.int32)
        dist.all_reduce(flags, op=dist.ReduceOp.MAX, group=self.group)
        choose, maintain = flags.tolist()
        if not choose and not maintain:
            return
        eligible = {r.request_id for r in prefill} if not pinned else set()
        if self.admission == "longest":
            # Custom selectors historically received rows in request insertion order.
            ready = [
                r
                for r in requests.values()
                if r.status == RequestStatus.RUNNING or r is front
            ]
        else:
            ready = [r for r in sched.running if r.status == RequestStatus.RUNNING]
            if front is not None:
                ready.append(front)
        required = old if pinned else None
        if required is None:
            required = next(
                (r.request_id for r in prefill if self.manager.requires_packed_kv(r)),
                None,
            )

        if not choose:
            states = self.gather(
                (
                    prior_info,
                    prior_info if pinned else None,
                    self.pool.get_num_free_blocks(),
                )
            )
        elif self.admission == "longest":
            rows = [
                DecodeRow(r.request_id, max(r.num_computed_tokens, r.num_prompt_tokens))
                for r in ready
                if r.num_tokens <= self.limit and r.request_id in eligible
            ]
            loads = self.gather(
                [
                    max(r.num_computed_tokens, r.num_prompt_tokens)
                    for r in ready
                    if r.num_tokens <= self.limit
                ]
            )
            choice = self.policy.select(
                rows,
                peer_positions=loads[1 - self.rank],
                rank=self.rank,
                step=self.step,
            )
            if choice is not None and choice not in {r.req_id for r in rows}:
                raise ValueError("head_tp policy selected an ineligible request")
            if required is not None:
                choice = required
            states = self.gather(
                (
                    prior_info,
                    describe(requests.get(choice)),
                    self.pool.get_num_free_blocks(),
                )
            )
        else:
            # Both ranks can derive the selected target's allocation from this
            # same pre-allocation snapshot, including when a forced lease wins.
            candidates = []
            if self.admission == "load":
                candidates = [
                    (
                        describe(r),
                        max(r.num_computed_tokens, r.num_prompt_tokens),
                        max(0, r.max_tokens - r.num_output_tokens),
                        r.num_tokens <= self.limit and r.request_id in eligible,
                    )
                    for r in ready
                ]
            gather_start = profile.start()
            snapshots = self.gather(
                (
                    prior_info,
                    describe(requests.get(required)),
                    self.pool.get_num_free_blocks(),
                    candidates,
                )
            )
            choose_start = profile.finish("snapshot", self.rank, gather_start)
            states = self._joint_lease_states(snapshots)
            profile.finish("choose", self.rank, choose_start)
            if not any(target for _, target, _ in states) and not any(
                lease.request for lease in self.leases
            ):
                return
        # Promise space for accepted requests without allocating future pages.
        # Both schedulers must protect the same remaining growth; otherwise two
        # partial prefills can occupy the pool and repeatedly preempt each other.
        outstanding = sum(lease.budget - len(lease.blocks) for lease in self.leases)
        free = [s[2] - outstanding for s in states]
        for owner, (old_info, target_info, _) in enumerate(states):
            lease = self.leases[owner]
            if lease.request and (
                old_info is None
                or old_info[1] == 0
                and (target_info is None or target_info[0] != lease.request)
            ):
                self._publish("drop", owner, lease, [], 0)
                self.pool.free_blocks(lease.blocks)
                for i in (0, 1):
                    free[i] += lease.budget
                lease.blocks = []
                lease.budget = 0
                lease.request = None
                if owner == self.rank:
                    self.local.free(self.manager.packed_request)
                    self.manager.packed_request = None
                    self.manager.packed_capacity = 0
            # A surviving lease must be retained, including on maintenance-only steps.
            assert not lease.request or (
                target_info and target_info[0] == lease.request
            )
            if target_info is None:
                continue
            req, pos, end, budget = target_info
            need = cdiv(end, 2 * self.block)
            delta = max(0, need - len(lease.blocks))
            if not delta and lease.request == req:
                continue
            commitment = max(0, budget - lease.budget)
            if min(free) < commitment:
                # An existing lease can only execute the tokens it has pages for.
                # Standard scheduler preemption frees the request if growth fails.
                continue
            fresh = lease.request is None
            lease.request = req
            lease.budget += commitment
            lease.blocks.extend(self.pool.get_new_blocks(delta))
            free = [v - commitment for v in free]
            dense = (
                list(self.local.req_to_blocks.get(req, ()))
                if self.rank == owner and fresh
                else []
            )
            self._publish(
                "pack" if fresh else "grow",
                owner,
                lease,
                dense,
                pos,
                grown_pages=0 if fresh else delta,
            )
            if self.rank == owner and fresh:
                self._replace_local(req, [self.pool.null_block] * cdiv(pos, self.block))
                self.pool.free_blocks(reversed(dense))
                self.manager.packed_request = req
                requests[req].head_tp_repack_on_resume = True
            if self.rank == owner:
                self.manager.packed_capacity = len(lease.blocks) * 2 * self.block

        self.manager.packed_growth_reserve = sum(
            lease.budget - len(lease.blocks) for lease in self.leases
        )

    def _joint_lease_states(self, snapshots):
        states = [[prior, forced, free] for prior, forced, free, _ in snapshots]
        if self.admission == "local" or any(forced for _, forced, _ in states):
            return states
        batches = [
            [
                AdmissionRow(info[0], length, info[1], remaining, eligible)
                for info, length, remaining, eligible in candidates
            ]
            for _, _, _, candidates in snapshots
        ]
        residents = [lease.request for lease in self.leases]
        selected = self.cost_model.choose(batches, residents)
        if selected is not None:
            owner, request = selected
            # Unpack the opposite direction before admitting a new owner.
            if residents[1 - owner] is None:
                states[owner][1] = next(
                    info for info, *_ in snapshots[owner][3] if info[0] == request
                )
        return states

    def release_finished(self):
        if not any(lease.request for lease in self.leases):
            return
        ids = self.gather(
            self.leases[self.rank].request in self.engine.scheduler.requests
        )
        for owner, lease in enumerate(self.leases):
            if lease.request is not None and not ids[owner]:
                self._publish("drop", owner, lease, [], 0)
                self.pool.free_blocks(lease.blocks)
                self.leases[owner] = Lease()
                if owner == self.rank:
                    self.manager.packed_request = None
                    self.manager.packed_capacity = 0

        self.manager.packed_growth_reserve = sum(
            lease.budget - len(lease.blocks) for lease in self.leases
        )

    def _replace_local(self, req, blocks):
        self.local.req_to_blocks[req] = blocks
        self.local.num_cached_block[req] = 0

    def _publish(
        self,
        action: LayoutAction,
        owner: int,
        lease: Lease,
        dense,
        pos: int,
        *,
        grown_pages: int = 0,
    ):
        slot = lease.slot if self.slot_limit > 1 else None
        key = owner if slot is None else slot
        if action == "pack":
            self.lease_generations[key] += 1
        if self.slot_limit == 1 and lease.members and self.rank not in lease.members:
            return
        assert lease.request is not None
        change = LayoutChange(
            action=action,
            owner=owner,
            request_id=lease.request,
            generation=self.lease_generations[key],
            packed=tuple(b.block_id for b in lease.blocks),
            dense=tuple(b.block_id for b in dense),
            position=pos,
            members=lease.members,
            head_counts=lease.head_counts,
            slot=slot,
            grown_pages=grown_pages,
        )
        self.engine.collective_rpc("change_head_tp_layout", args=(change,))
        log = (
            logger.debug if action == "grow" and len(change.packed) < 2 else logger.info
        )
        log(
            "Request-level TP %s owner=%d rank=%d position=%d physical_pages=%d",
            action,
            owner,
            self.rank,
            pos,
            len(change.packed),
        )
