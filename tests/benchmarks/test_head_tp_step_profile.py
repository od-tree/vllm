# SPDX-License-Identifier: Apache-2.0

import json
import sys

import pytest

from benchmarks.kernels.head_tp.h100.analyze_request_replay import (
    main as analyze_replay,
)
from benchmarks.kernels.head_tp.h100.analyze_step_timings import graph_records
from benchmarks.kernels.head_tp.h100.summarize_kv_work import load_rank, world_size
from benchmarks.kernels.head_tp.summarize_step_profile import summarize
from vllm.v1.head_tp_profile import KVWork, KVWorkProfile


def test_profile_excludes_a_discontinuous_decode_and_keeps_idle_peer():
    # One FULL graph is missing between steps 2 and 4. Only the later,
    # longer consecutive run should contribute to the statistics.
    events = []
    for rank in (0, 1):
        for step in [0, 1, 2, 4, 5, 6, 7, 8, 9]:
            start = step * 0.01
            events.append(
                dict(
                    stage="replay",
                    rank=rank,
                    start=start,
                    ms=7.0,
                    packed=True,
                    bucket=1,
                    lengths=[100 + step] if rank == 0 else [],
                )
            )
            events.append(dict(stage="replay_gap", rank=rank, start=start, ms=step))
    client = dict(rep=1, records=[dict(rank=0, n=100, generated=10, start=0, finish=1)])
    summary = summarize(events, client, packed=True, min_steps=3)
    for r in summary["ranks"].values():
        assert r["intervals"] == 3
        # The selected intervals start on 5, 6, 7 and end on 6, 7, 8.
        assert r["stages"]["replay_gap"]["mean_ms"] == 7


def test_profile_splits_an_idle_peers_run_at_a_missing_dispatch():
    events = []
    for rank in (0, 1):
        for step in range(12):
            if rank == 1 and step == 5:
                continue
            start = step * 0.01
            events.append(
                dict(
                    stage="replay",
                    rank=rank,
                    start=start,
                    ms=7.0,
                    packed=True,
                    bucket=1,
                    lengths=[100 + step] if rank == 0 else [],
                    dp_call=step,
                )
            )
            events.append(
                dict(
                    stage="replay_gap",
                    rank=rank,
                    start=start,
                    ms=100.0 if (rank, step) == (1, 6) else 3.0,
                )
            )
    client = dict(rep=1, records=[dict(rank=0, n=100, generated=12, start=0, finish=1)])
    summary = summarize(events, client, packed=True, min_steps=3)
    for rank in summary["ranks"].values():
        assert rank["intervals"] == 3
        assert rank["stages"]["replay_gap"]["mean_ms"] == 3.0


def test_kv_profile_distinguishes_empty_and_unclosed_rank(tmp_path):
    empty = KVWorkProfile(0, 4, str(tmp_path))
    empty.close()
    empty.close()
    assert world_size(tmp_path) == 4
    assert load_rank(tmp_path, 0, 4) == {}

    active = KVWorkProfile(1, 4, str(tmp_path))
    active.record(
        dp_call=7,
        bucket=4,
        packed=True,
        dummy=True,
        rows=0,
        tokens=0,
        work=KVWork(0, 2048, 1),
        dp_num_reqs=4,
        packed_routes=((2047, 1),),
    )
    try:
        with pytest.raises(ValueError, match="clean-close marker"):
            load_rank(tmp_path, 1, 4)
    finally:
        active.close()
    rows = load_rank(tmp_path, 1, 4)
    assert list(rows) == [7] and rows[7]["sharded_kv_head_tokens"] == 2048


def test_incomplete_replay_counts_planned_requests_in_slo(tmp_path, monkeypatch):
    baseline, candidate, out = (
        tmp_path / name for name in ("base", "candidate", "out")
    )
    baseline.mkdir()
    candidate.mkdir()
    plan = [
        dict(row=i, n=16, generated=2, arrival_s=float(i), prompt_sha256=str(i))
        for i in range(2)
    ]
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan))
    complete = [
        dict(row, scheduled=i, start=i, first=i + 0.01, last=i + 0.02, end=i + 0.02)
        for i, row in enumerate(plan)
    ]
    (baseline / "formal.jsonl").write_text("\n".join(map(json.dumps, complete)))
    (candidate / "formal.jsonl").write_text(json.dumps(complete[1]))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "analyze_request_replay.py",
            str(baseline),
            str(candidate),
            "--out",
            str(out),
            "--plan",
            str(plan_path),
            "--allow-incomplete",
        ],
    )
    analyze_replay()
    cohort = json.loads((out / "cohorts.json").read_text())["all"]["candidate"]
    assert cohort["requests"] == 2 and cohort["completed"] == 1
    assert cohort["planned_pass_fraction"]["20"] == 0.5


def test_graph_join_rejects_a_repeated_launch_correlation(tmp_path):
    trace = tmp_path / "trace.json"
    trace.write_text(
        json.dumps(
            {
                "traceEvents": [
                    dict(
                        ph="X",
                        cat="cuda_runtime",
                        name="cudaGraphLaunch",
                        ts=ts,
                        args={"correlation": 7},
                    )
                    for ts in (10, 20)
                ]
            }
        )
    )
    with pytest.raises(ValueError, match="ambiguous graph launch"):
        graph_records(trace)
