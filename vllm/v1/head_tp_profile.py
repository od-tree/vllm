# SPDX-License-Identifier: Apache-2.0
"""Opt-in, per-process timing for a native-DP versus Head-TP serving run."""

import json
import os
from collections import deque
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from typing import NamedTuple

import torch

from vllm import envs

DIRECTORY = envs.VLLM_HEAD_TP_PROFILE_DIR
KV_DIRECTORY = envs.VLLM_HEAD_TP_KV_PROFILE_DIR


class KVWork(NamedTuple):
    dense: int
    sharded: int
    active_packed: int


class KVWorkProfile:
    """Buffer host-side KV demand records keyed by synchronized dispatch."""

    def __init__(self, rank: int, world_size: int, directory: str):
        self.rank = rank
        self.world_size = world_size
        self.path = Path(directory)
        self.log = None
        self.records = 0
        self.closed = False

    def _open_log(self):
        if self.log is None:
            self.path.mkdir(parents=True, exist_ok=True)
            self.log = (self.path / f"kv-work-rank-{self.rank}.jsonl").open(
                "x", buffering=256 * 1024
            )
        return self.log

    def record(
        self,
        *,
        dp_call,
        bucket,
        packed,
        dummy,
        rows,
        tokens,
        work: KVWork,
        dp_num_reqs,
        packed_routes,
    ):
        log = self._open_log()
        record = dict(
            rank=self.rank,
            step=dp_call,
            stamp=perf_counter(),
            bucket=bucket,
            packed=packed,
            dummy=dummy,
            rows=rows,
            scheduled_tokens=tokens,
            dense_kv_head_tokens=work.dense,
            sharded_kv_head_tokens=work.sharded,
            active_packed_requests=work.active_packed,
            dp_num_reqs=dp_num_reqs,
            packed_routes=packed_routes if packed else (),
        )
        log.write(json.dumps(record, separators=(",", ":")) + "\n")
        self.records += 1

    def close(self):
        if self.closed:
            return
        self._open_log().close()
        (self.path / f"kv-work-rank-{self.rank}.done").write_text(
            json.dumps(
                {
                    "version": 1,
                    "rank": self.rank,
                    "world_size": self.world_size,
                    "records": self.records,
                }
            )
        )
        self.closed = True


@lru_cache
def _output(pid: int):
    assert DIRECTORY is not None
    path = Path(DIRECTORY)
    path.mkdir(parents=True, exist_ok=True)
    return (path / f"steps-{pid}.jsonl").open("a", buffering=1)


def _write(rank, stage, start, ms, **fields):
    record = dict(rank=rank, stage=stage, start=start, ms=ms, **fields)
    _output(os.getpid()).write(json.dumps(record, separators=(",", ":")) + "\n")


def start():
    return perf_counter() if DIRECTORY else None


def finish(stage, rank, stamp):
    """Return the start of the next section, excluding this record's write."""
    if stamp is not None:
        elapsed = (perf_counter() - stamp) * 1000
        _write(rank, stage, stamp, elapsed)
        return perf_counter()
    return None


class ReplayProfile:
    """Resolve completed event pairs on later steps without a device sync."""

    def __init__(self):
        self.pending = deque()
        self.previous_end = None

    def drain(self, rank):
        while self.pending and self.pending[0][2].query():
            stamp, start_event, end_event, previous, fields = self.pending.popleft()
            _write(rank, "replay", stamp, start_event.elapsed_time(end_event), **fields)
            if previous is not None:
                _write(
                    rank,
                    "replay_gap",
                    stamp,
                    previous.elapsed_time(start_event),
                    dp_call=fields.get("dp_call"),
                )

    def replay(
        self, manager, desc, batch, rank, dummy, *, dp_call=None, plan_reused=False
    ):
        self.drain(rank)
        fields = dict(
            dp_call=dp_call,
            plan_reused=plan_reused,
            bucket=desc.num_tokens,
            packed=desc.packed_heads,
            asymmetric_graph=desc.asymmetric_heads,
            lengths=[]
            if dummy
            else batch.num_computed_tokens_np[: batch.num_reqs].tolist(),
        )
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        stamp = perf_counter()
        start_event.record()
        output = manager.run_fullgraph(desc)
        end_event.record()
        self.pending.append((stamp, start_event, end_event, self.previous_end, fields))
        self.previous_end = end_event
        return output
