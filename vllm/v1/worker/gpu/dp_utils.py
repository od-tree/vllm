# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from enum import IntEnum

import torch
import torch.distributed as dist

from vllm.config import ParallelConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.config.fault_tolerance import ft_tp_barrier_required
from vllm.distributed.parallel_state import get_dp_group, get_tp_group
from vllm.v1.worker.dp_utils import should_skip_dp_coordination
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    CudaGraphManager,
)
from vllm.v1.worker.ubatch_utils import check_ubatch_thresholds, get_num_ubatches


class _DispatchField(IntEnum):
    TOKENS = 0
    GRAPH_MODE = 1
    UNIFORM_TOKENS = 2
    MAX_QUERY_LEN = 3
    UBATCH = 4
    REQUESTS = 5
    SKIP_DRAFTS = 6
    PACKED = 7
    ROUTES = 8


@dataclass(frozen=True)
class DPSyncState:
    """What a `dispatch_cg_and_sync_dp` call agreed across DP ranks.

    Every field is identical on every rank, so callers can branch on them
    without disagreeing about whether to run a collective. Never add a per-rank
    value here.
    """

    # Per-rank token counts, for the forward context. All entries hold the
    # agreed padded count, unless `eager`, where nothing was padded.
    num_tokens_across_dp: torch.Tensor
    # Agreed uniform decode length. None means the ranks disagreed, which is an
    # answer, not "unknown".
    uniform_token_count: int | None
    # Agreed query-length bound. None disables varlen decode graphs.
    max_query_len: int | None
    # Whether the ranks agreed to run eager. A dispatch reusing this must run
    # eager too; no shape was agreed, so picking a graph per rank would diverge.
    eager: bool
    # Largest real request count scheduled on any rank before graph padding.
    num_reqs: int
    # Whether every rank's scheduler found that none of its requests can use this
    # step's drafts, so all ranks skip drafting together.
    skip_drafts: bool = False
    needs_packed_kv: bool = False
    packed_routes: tuple[tuple[int, int], ...] = ()
    full_decode: bool = False
    plan_reused: bool = False


@dataclass(frozen=True)
class DecodeDispatch:
    num_reqs: int
    num_tokens: int
    uniform_token_count: int | None
    max_query_len: int | None
    need_eager: bool
    num_active_loras: int
    allow_ubatching: bool
    allow_skip_drafts: bool
    needs_packed_kv: bool | None


class DecodePlanWindow:
    """Reuse a FULL single-token dispatch plan after a unanimous DP vote."""

    def __init__(self, steps: int):
        self.steps = steps
        self.remaining = 0
        self.plan: tuple[BatchExecutionDescriptor, DPSyncState] | None = None
        self.local_dispatch: DecodeDispatch | None = None
        self.local_bucket = 0
        self.vote = torch.zeros(1, dtype=torch.int32, device="cpu")
        self.native_vote: torch.Tensor | None = None
        self.counts: Counter[str] = Counter()

    def invalidate_layout(self) -> None:
        # Keep the scheduled vote so ranks without this layout update enter
        # the same collective before they refresh their plans.
        self.local_dispatch = None

    def reuse(
        self,
        dispatch: DecodeDispatch,
        graph_manager: CudaGraphManager | None,
        local_routes: tuple[tuple[int, int], ...],
        dp_size: int,
        dp_rank: int,
    ) -> tuple[BatchExecutionDescriptor, DPSyncState] | None:
        if self.remaining == 0:
            if self.plan is not None:
                self.counts["expired"] += 1
            return None
        assert self.plan is not None
        desc, sync = self.plan
        local_bucket = self.local_bucket
        routes = tuple((pos + 1, n) if n else (pos, n) for pos, n in sync.packed_routes)
        slots = len(local_routes)
        expected = routes[dp_rank * slots : (dp_rank + 1) * slots]
        if self.local_dispatch is None:
            veto = "layout_changed"
        elif dispatch.need_eager or dispatch.uniform_token_count != 1:
            veto = "not_uniform_graph"
        elif graph_manager is None or desc not in graph_manager.graphs:
            veto = "graph_unavailable"
        elif len(routes) != dp_size * slots or expected != local_routes:
            veto = "route_changed"
        else:
            veto = None
            if self.local_dispatch != dispatch:
                if (
                    sync.needs_packed_kv
                    or replace(
                        self.local_dispatch,
                        num_reqs=dispatch.num_reqs,
                        num_tokens=dispatch.num_tokens,
                    )
                    != dispatch
                ):
                    veto = "dispatch_changed"
                else:
                    local_desc = graph_manager.dispatch(
                        dispatch.num_reqs,
                        dispatch.num_tokens,
                        1,
                        dispatch.num_active_loras,
                        max_query_len=dispatch.max_query_len,
                    )
                    if local_desc.cg_mode != CUDAGraphMode.FULL:
                        veto = "not_uniform_graph"
                    else:
                        local_bucket = local_desc.num_tokens

        num_reqs = sync.num_reqs
        if sync.needs_packed_kv:
            self.vote.fill_(int(veto is None))
            get_dp_group().cpu_all_reduce_(self.vote)
            if int(self.vote.item()) != dp_size:
                self.counts[veto or "peer_veto"] += 1
                return None
        else:
            # With native attention, local rows can change while the global
            # graph bucket remains the same. Zero marks a veto; real and
            # dummy FULL decode dispatches both have a positive local bucket.
            if self.native_vote is None:
                self.native_vote = torch.zeros(
                    2, dp_size, dtype=torch.int32, device="cpu"
                )
            vote = self.native_vote
            vote.zero_()
            if veto is None:
                vote[0, dp_rank] = local_bucket
                vote[1, dp_rank] = dispatch.num_reqs
            get_dp_group().cpu_all_reduce_(vote)
            buckets = vote[0]
            if int(buckets.min()) == 0:
                self.counts[veto or "peer_veto"] += 1
                return None
            if int(buckets.max()) != desc.num_tokens:
                self.counts["bucket_changed"] += 1
                return None
            num_reqs = int(vote[1].max())

        self.remaining -= 1
        self.counts["packed_reuse" if sync.needs_packed_kv else "native_reuse"] += 1
        if (
            not sync.plan_reused
            or routes != sync.packed_routes
            or num_reqs != sync.num_reqs
        ):
            sync = replace(
                sync, packed_routes=routes, num_reqs=num_reqs, plan_reused=True
            )
        self.plan = desc, sync
        self.local_dispatch = dispatch
        self.local_bucket = local_bucket
        return self.plan

    def remember(
        self,
        dispatch: DecodeDispatch,
        desc: BatchExecutionDescriptor,
        sync: DPSyncState | None,
        local_bucket: int,
    ) -> None:
        self.remaining = 0
        self.plan = None
        self.local_dispatch = None
        if sync is not None and sync.full_decode:
            self.plan = desc, sync
            if desc.cg_mode == CUDAGraphMode.FULL:
                self.local_dispatch = dispatch
                self.local_bucket = local_bucket
            self.remaining = self.steps - 1
            self.counts["refresh"] += 1
        else:
            self.counts["ineligible"] += 1


def sync_cudagraph_and_dp_padding(
    cudagraph_manager: CudaGraphManager | None,
    desired_batch_desc: BatchExecutionDescriptor,
    num_tokens: int,
    num_reqs: int,
    uniform_token_count: int | None,
    dp_size: int,
    dp_rank: int,
    max_query_len: int | None = None,
    num_active_loras: int = 0,
    parallel_config: ParallelConfig | None = None,
    allow_ubatching: bool = False,
    uniform_decode: bool = False,
    allow_skip_drafts: bool = False,
    needs_packed_kv: bool | None = None,
    packed_route: tuple[int, int] | None = None,
    packed_batch_routes: tuple[tuple[int, int], ...] = (),
    track_decode_plan: bool = False,
) -> tuple[BatchExecutionDescriptor, DPSyncState | None]:
    """Coordinates the batch descriptor and DP padding across all ranks.

    Returns (synced_batch_desc, sync). `sync` is None when no rank has work.
    """
    assert dp_size > 1, "DP size must be greater than 1"
    field = _DispatchField
    width = field.PACKED if needs_packed_kv is None else field.ROUTES
    if packed_route is not None:
        width = field.ROUTES + 1
    if packed_batch_routes:
        width = field.ROUTES + 2 * len(packed_batch_routes)
    tensor = torch.zeros(width, dp_size, dtype=torch.int32, device="cpu")
    tensor[field.TOKENS, dp_rank] = num_tokens
    tensor[field.GRAPH_MODE, dp_rank] = desired_batch_desc.cg_mode.value
    tensor[field.UNIFORM_TOKENS, dp_rank] = uniform_token_count or 0  # None = 0
    tensor[field.MAX_QUERY_LEN, dp_rank] = max_query_len or -1  # None = -1
    tensor[field.UBATCH, dp_rank] = int(allow_ubatching)
    tensor[field.REQUESTS, dp_rank] = num_reqs
    tensor[field.SKIP_DRAFTS, dp_rank] = int(allow_skip_drafts)
    if needs_packed_kv is not None:
        tensor[field.PACKED, dp_rank] = int(needs_packed_kv)
    if packed_route is not None:
        tensor[field.ROUTES, dp_rank], tensor[field.PACKED, dp_rank] = packed_route
    if packed_batch_routes:
        tensor[field.PACKED, dp_rank] = int(any(n for _, n in packed_batch_routes))
        tensor[field.ROUTES :, dp_rank] = torch.tensor(
            packed_batch_routes, dtype=tensor.dtype
        ).flatten()
    if should_skip_dp_coordination():
        tensor[:] = tensor[:, dp_rank, None].clone()
    else:
        get_dp_group().cpu_all_reduce_(tensor)

    # Full width, dead slots included: returned in DPSyncState, whose
    # consumers index it by original dp_rank.
    num_tokens_across_dp_full = tensor[field.TOKENS]
    routes = (
        tuple(zip(tensor[field.ROUTES].tolist(), tensor[field.PACKED].tolist()))
        if packed_route is not None
        else ()
    )

    if packed_batch_routes:
        # Global index = owner * slots_per_owner + local lease slot.
        routes = tuple(map(tuple, tensor[field.ROUTES :].T.reshape(-1, 2).tolist()))

    if parallel_config is not None and parallel_config.enable_fault_tolerance:
        # Per-step barrier over the TP cpu group: a faulted sibling stops
        # arriving, so survivors fail here on the host instead of leaving
        # an orphaned TP collective running on device.
        if ft_tp_barrier_required(parallel_config):
            dist.barrier(group=get_tp_group().cpu_group)

        if dead_dp_ranks := get_dp_group().dead_dp_ranks:
            # Drop the failed ranks' columns so the min / all(==1) agreements
            # below only see ranks that are still running.
            tensor = tensor[:, [r for r in range(dp_size) if r not in dead_dp_ranks]]

    # With dead DP ranks (FT), the dead ranks' columns were dropped above:
    # dim 1 (per-rank) of these rows covers live ranks only.
    num_tokens_across_dp = tensor[field.TOKENS]
    cg_mode_across_dp = tensor[field.GRAPH_MODE]
    uniform_token_counts_across_dp = tensor[field.UNIFORM_TOKENS]
    max_query_lens_across_dp = tensor[field.MAX_QUERY_LEN]
    allow_ubatching_across_dp = tensor[field.UBATCH]
    num_reqs_across_dp = tensor[field.REQUESTS]
    allow_skip_drafts_across_dp = tensor[field.SKIP_DRAFTS]
    packed = width > field.PACKED and bool(tensor[field.PACKED].any())
    skip_drafts = bool(torch.all(allow_skip_drafts_across_dp == 1))

    # If ranks disagree on the uniform token count, or its 0 (means None) set to None
    synced_uniform_token_count: int | None = int(uniform_token_counts_across_dp[0])
    if synced_uniform_token_count == 0 or not torch.all(
        uniform_token_counts_across_dp == synced_uniform_token_count
    ):
        synced_uniform_token_count = None

    # Varlen decode graphs need the same query-length bound on every rank.
    synced_max_query_len: int | None = None
    if bool(torch.all(max_query_lens_across_dp != -1)):
        synced_max_query_len = int(max_query_lens_across_dp.max())

    if torch.all(num_tokens_across_dp == 0).item():
        synced_desc = BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.NONE, num_tokens=0, num_reqs=0
        )
        return synced_desc, None

    if torch.all(allow_ubatching_across_dp == 1):
        # This rank voted too, so its caller passed a config.
        assert parallel_config is not None
        # A uniform decode only if every rank runs the same uniform query
        # length, so every rank reaches the same answer here.
        uniform_decode_across_dp = uniform_decode and torch.all(
            uniform_token_counts_across_dp == (uniform_token_count or 0)
        )
        if check_ubatch_thresholds(
            parallel_config,
            # Thresholds only grow with the token count, so holding the smallest
            # rank to them holds every rank to them.
            int(num_tokens_across_dp.min()),
            uniform_decode=uniform_decode_across_dp,
        ):
            # Expert all-to-all requires every rank to split and pad equally.
            # Empty microbatches run as dummy batches.
            ubatch_num_tokens = int(num_tokens_across_dp.max())
            num_ubatches = get_num_ubatches(parallel_config)
            ubatch_desc = None
            if cudagraph_manager is not None:
                # Match a FULL microbatched CUDA graph, falling back to an eager
                # descriptor if no graph matches.
                ubatch_desc = cudagraph_manager.dispatch(
                    num_reqs,
                    ubatch_num_tokens,
                    synced_uniform_token_count,
                    num_active_loras=num_active_loras,
                    num_ubatches=num_ubatches,
                )
                if 2 * int(num_tokens_across_dp.min()) < ubatch_desc.num_tokens:
                    # If one rank has an empty second microbatch, run without
                    # CUDA graphs.
                    ubatch_desc = None
            if ubatch_desc is None:
                ubatch_desc = BatchExecutionDescriptor(
                    cg_mode=CUDAGraphMode.NONE,
                    num_tokens=ubatch_num_tokens,
                    num_reqs=num_reqs,
                    num_ubatches=num_ubatches,
                )
            # Refresh the token count to include CUDA graph padding.
            ubatch_num_tokens = ubatch_desc.num_tokens
            return ubatch_desc, DPSyncState(
                num_tokens_across_dp=torch.full_like(
                    num_tokens_across_dp_full, ubatch_num_tokens
                ),
                uniform_token_count=synced_uniform_token_count,
                max_query_len=synced_max_query_len,
                eager=ubatch_desc.cg_mode == CUDAGraphMode.NONE,
                num_reqs=int(num_reqs_across_dp.max()),
                skip_drafts=skip_drafts,
                needs_packed_kv=packed,
                packed_routes=routes,
            )

    synced_cg_mode = CUDAGraphMode(int(cg_mode_across_dp.min()))

    if packed and (
        synced_uniform_token_count != 1
        or synced_cg_mode != CUDAGraphMode.FULL
        or cudagraph_manager is None
        or not cudagraph_manager.cudagraph_mode.separate_routine()
    ):
        # Mixed/prefill packed attention has no FULL decode graph. Decide
        # after the vote so an unused lease cannot downgrade a native batch.
        synced_cg_mode = CUDAGraphMode.NONE

    # If any rank wants to run eager, all ranks run eager
    if synced_cg_mode == CUDAGraphMode.NONE:
        return (
            BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.NONE,
                num_tokens=num_tokens,
                num_reqs=num_reqs,
                num_active_loras=desired_batch_desc.num_active_loras,
            ),
            DPSyncState(
                num_tokens_across_dp=num_tokens_across_dp_full,
                uniform_token_count=synced_uniform_token_count,
                max_query_len=synced_max_query_len,
                eager=True,
                num_reqs=int(num_reqs_across_dp.max()),
                skip_drafts=skip_drafts,
                needs_packed_kv=packed,
                packed_routes=routes,
            ),
        )

    assert cudagraph_manager is not None, (
        "cudagraph_manager should only be None during profile run, "
        "where synced_cg_mode must be NONE across all DP ranks"
    )
    synced_num_tokens = int(num_tokens_across_dp.max())

    # Dispatch for the final synced values, use num_reqs instead of synced_num_reqs
    # so we don't perform request padding for PIECEWISE graphs.
    # num_active_loras is per-rank and doesn't need cross-rank agreement.
    synced_desc = cudagraph_manager.dispatch(
        num_reqs,
        synced_num_tokens,
        synced_uniform_token_count,
        num_active_loras=num_active_loras,
        max_query_len=synced_max_query_len,
    )

    if packed:
        synced_desc = synced_desc.for_packed_decode()

    # Update num_tokens_across_dp to reflect padded size.
    num_tokens_across_dp_full[:] = synced_desc.num_tokens

    return synced_desc, DPSyncState(
        num_tokens_across_dp=num_tokens_across_dp_full,
        uniform_token_count=synced_uniform_token_count,
        max_query_len=synced_max_query_len,
        eager=False,
        num_reqs=int(num_reqs_across_dp.max()),
        skip_drafts=skip_drafts,
        needs_packed_kv=packed,
        packed_routes=routes,
        full_decode=(
            track_decode_plan
            and synced_cg_mode == CUDAGraphMode.FULL
            and synced_uniform_token_count == 1
            and all(n in (0, 1) for _, n in routes)
        ),
    )


def dispatch_cg_and_sync_dp(
    cudagraph_manager: CudaGraphManager | None,
    num_reqs: int,
    num_tokens: int,
    uniform_token_count: int | None,
    dp_size: int,
    dp_rank: int,
    max_query_len: int | None = None,
    need_eager: bool = False,
    num_active_loras: int = 0,
    parallel_config: ParallelConfig | None = None,
    allow_ubatching: bool = False,
    uniform_decode: bool = False,
    allow_skip_drafts: bool = False,
    dp_sync_state: DPSyncState | None = None,
    needs_packed_kv: bool | None = None,
    packed_route: tuple[int, int] | None = None,
    packed_batch_routes: tuple[tuple[int, int], ...] = (),
    decode_plan_window: DecodePlanWindow | None = None,
) -> tuple[BatchExecutionDescriptor, DPSyncState | None]:
    """Pick a cudagraph descriptor for this batch, agreeing it across DP ranks.

    Runs a collective when dp_size > 1 so every rank dispatches to the same
    shape. Pass `dp_sync_state` from a dispatch already made over this same batch (a
    drafter's prefill runs the target's batch shape) to reuse that agreement
    instead, with no collective.

    Args:
        cudagraph_manager: Manager to dispatch against. May be None only when
            `need_eager` is True (profile run).
        num_reqs: Requests in this rank's batch.
        num_tokens: Tokens in this rank's batch, already padded by the caller.
        uniform_token_count: Per-request token count if this rank's batch is a
            uniform decode, else None. `dp_sync_state.uniform_token_count` takes its
            place when a sync is reused, since that one is agreed across ranks.
        dp_size: Data-parallel world size. 1 skips all cross-rank work.
        dp_rank: This rank's index in the DP group.
        max_query_len: Upper bound on per-request query length, for selecting
            varlen decode graphs. None, as for a batch with a prefill, keeps
            the batch out of graphs that constrain it. Reusing a sync replaces
            this with `dp_sync_state.max_query_len`, including when it is None.
        need_eager: Force `CUDAGraphMode.NONE` instead of dispatching.
        num_active_loras: Active LoRA count for this rank. Does not need
            cross-rank agreement; it never changes a bucket's token count.
        parallel_config: Only needed for FT coordination and to decide whether
            to microbatch, so callers that do neither can leave it out.
        allow_ubatching: Whether this rank's batch may be split into
            microbatches. Agreed across ranks before it takes effect.
        uniform_decode: Whether this rank's batch is a uniform decode, used
            to pick the microbatching split.
        allow_skip_drafts: Whether this rank allows skipping drafts, because
            none of its requests can use this step's drafts. Agreed across ranks
            (all must allow it) into `DPSyncState.skip_drafts`.
        needs_packed_kv: Whether this rank scheduled a packed request. None
            disables the vote unless packed_route is supplied.
        packed_route: Scheduled (KV position, token count) on this rank.
            For packed deployments an idle rank contributes (-1, 0).
        packed_batch_routes: One local route per packed lease slot.
        dp_sync_state: Agreement from a prior dispatch over this same batch, to reuse.
            Must come from a batch with this same padded `num_tokens` and the
            same `uniform_token_count`; `num_reqs` may differ, as neither
            depends on it. Passing a sync from a different batch is a caller
            error and trips an assert.
        decode_plan_window: Optional bounded consensus-based reuse across
            ordinary single-token decode steps in a fixed DP world.

    Returns:
        (batch_desc, sync), where `sync` is this batch's agreement for a later
        dispatch to reuse. It is None when `dp_size` is 1 or no rank has work.

    """
    local_dispatch = None
    if decode_plan_window is not None and not should_skip_dp_coordination():
        assert dp_size > 1 and dp_sync_state is None
        local_dispatch = DecodeDispatch(
            num_reqs,
            num_tokens,
            uniform_token_count,
            max_query_len,
            need_eager,
            num_active_loras,
            allow_ubatching,
            allow_skip_drafts,
            needs_packed_kv,
        )
        routes = (packed_route,) if packed_route is not None else packed_batch_routes
        if reused := decode_plan_window.reuse(
            local_dispatch, cudagraph_manager, routes, dp_size, dp_rank
        ):
            return reused

    reuse_eager = dp_sync_state is not None and dp_sync_state.eager

    if need_eager or reuse_eager:
        batch_desc = BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.NONE,
            num_tokens=num_tokens,
            num_reqs=num_reqs,
            num_active_loras=num_active_loras,
        )
    else:
        assert cudagraph_manager is not None, (
            "cudagraph_manager should only be None during profile run, "
            "where need_eager must be True"
        )
        batch_desc = cudagraph_manager.dispatch(
            num_reqs,
            num_tokens,
            dp_sync_state.uniform_token_count if dp_sync_state else uniform_token_count,
            num_active_loras=num_active_loras,
            max_query_len=(
                dp_sync_state.max_query_len if dp_sync_state else max_query_len
            ),
        )

    if dp_size == 1:
        return batch_desc, None

    if dp_sync_state is not None:
        assert dp_sync_state.num_tokens_across_dp[dp_rank] == num_tokens, (
            "reusing a DP sync taken over a different batch"
        )
        assert (
            dp_sync_state.uniform_token_count is None
            or uniform_token_count == dp_sync_state.uniform_token_count
        ), "reusing a DP sync taken over a different batch"
        if not dp_sync_state.eager and batch_desc.num_tokens != num_tokens:
            # Capture sizes can differ between managers, so this one may
            # pad further. Every rank pads alike, so report what will run.
            dp_sync_state = replace(
                dp_sync_state,
                num_tokens_across_dp=torch.full_like(
                    dp_sync_state.num_tokens_across_dp, batch_desc.num_tokens
                ),
            )
        return batch_desc, dp_sync_state

    desc, sync = sync_cudagraph_and_dp_padding(
        cudagraph_manager,
        batch_desc,
        num_tokens,
        num_reqs,
        uniform_token_count,
        dp_size,
        dp_rank,
        max_query_len=max_query_len,
        parallel_config=parallel_config,
        num_active_loras=num_active_loras,
        allow_ubatching=allow_ubatching,
        uniform_decode=uniform_decode,
        allow_skip_drafts=allow_skip_drafts,
        needs_packed_kv=needs_packed_kv,
        packed_route=packed_route,
        packed_batch_routes=packed_batch_routes,
        track_decode_plan=local_dispatch is not None,
    )
    if local_dispatch is not None:
        assert decode_plan_window is not None
        decode_plan_window.remember(local_dispatch, desc, sync, batch_desc.num_tokens)
    return desc, sync
