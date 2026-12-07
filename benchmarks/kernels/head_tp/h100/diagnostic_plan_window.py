# SPDX-License-Identifier: Apache-2.0
"""Diagnostic DP-plan reuse. Each reuse is gated by consensus on CPU."""

import os
import time
from dataclasses import replace

import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.parallel_state import get_dp_group
from vllm.v1.worker.gpu.dp_utils import dispatch_cg_and_sync_dp

_WINDOW = int(os.environ.get("HEADTP_PLAN_WINDOW", "1"))


class DiagnosticWindow:
    def __init__(self):
        self.agreement = None
        self.signature = None
        self.remaining = 0
        self.vote = torch.zeros(1, dtype=torch.int32, device="cpu")
        self.calls = self.hits = self.rejected = 0

    def dispatch(self, *args, request_ids, **kwargs):
        if _WINDOW == 1:
            return dispatch_cg_and_sync_dp(*args, **kwargs)
        if kwargs.get("decode_plan_window") is not None:
            raise ValueError("Use either the diagnostic window or the runner window")
        _, num_reqs, num_tokens, count, world, rank = args
        self.calls += 1
        if self.calls % 256 == 0:
            print(
                f"headtp_window rank={rank} calls={self.calls - 1} reused={self.hits} "
                f"rejected={self.rejected} monotonic={time.perf_counter():.6f}",
                flush=True,
            )
        routes = kwargs.get("packed_batch_routes", ())
        signature = (
            tuple(request_ids),
            num_reqs,
            num_tokens,
            count,
            kwargs.get("max_query_len"),
            kwargs.get("num_active_loras"),
            kwargs.get("allow_skip_drafts"),
            kwargs.get("allow_ubatching"),
        )
        if self.remaining > 0:
            desc, sync = self.agreement
            predicted = tuple(
                (pos + 1, n) if n else (pos, n) for pos, n in sync.packed_routes
            )
            expected_local = predicted[rank * len(routes) : (rank + 1) * len(routes)]
            reusable = (
                count == 1
                and not kwargs.get("need_eager")
                and kwargs.get("uniform_decode")
                and signature == self.signature
                and tuple(routes) == expected_local
            )
            with torch.profiler.record_function("gap.window.guard"):
                self.vote.fill_(int(reusable))
                get_dp_group().cpu_all_reduce_(self.vote)
                reuse = int(self.vote.item()) == world
            if not reuse:
                self.rejected += 1
            if reuse:
                self.hits += 1
                with torch.profiler.record_function("gap.window.reuse"):
                    self.remaining -= 1
                    sync = replace(sync, packed_routes=predicted)
                    self.agreement = desc, sync
                    return desc, sync
        with torch.profiler.record_function("gap.window.refresh"):
            desc, sync = dispatch_cg_and_sync_dp(*args, **kwargs)
        self.remaining = 0
        self.agreement = None
        # These properties are agreed by the full dispatch on both ranks.
        if (
            world == 2
            and sync is not None
            and not sync.eager
            and desc.cg_mode == CUDAGraphMode.FULL
            and desc.packed_heads
            and sync.uniform_token_count == 1
            and sync.packed_routes
            and all(n in (0, 1) for _, n in sync.packed_routes)
        ):
            self.agreement = desc, sync
            self.signature = signature
            self.remaining = _WINDOW - 1
        return desc, sync
