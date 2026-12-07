# SPDX-License-Identifier: Apache-2.0
"""Join two workers' uniform-decode KV-work records by DP dispatch ID."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean


def load_rank(directory, rank):
    if not (directory / f"kv-work-rank-{rank}.done").is_file():
        raise ValueError(f"rank {rank} has no clean-close marker")
    rows = {}
    for line in (directory / f"kv-work-rank-{rank}.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["rank"] != rank or row["step"] in rows:
            raise ValueError(f"wrong rank or duplicate dispatch: {row}")
        rows[row["step"]] = row
    return rows


def load_graphs(directory):
    result = {}
    if directory is None:
        return result
    for path in directory.glob("steps-*.jsonl"):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            call = row.get("dp_call")
            if call is None or row["stage"] not in ("replay", "replay_gap"):
                continue
            key = (row["rank"], call, row["stage"])
            if key in result:
                raise ValueError(f"duplicate GPU timing for {key}")
            result[key] = row["ms"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--requests", type=Path, required=True, help="formal.jsonl")
    parser.add_argument("--graph-profile", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    requests = [json.loads(s) for s in args.requests.read_text().splitlines()]
    start = min(r["scheduled"] for r in requests)
    end = max(r["end"] for r in requests)
    rank0, rank1 = (load_rank(args.profile, rank) for rank in range(2))
    graphs = load_graphs(args.graph_profile)
    rows = []
    for step in sorted(rank0.keys() | rank1.keys()):
        a, b = rank0.get(step), rank1.get(step)
        present = [r for r in (a, b) if r is not None]
        if not any(start <= r["stamp"] <= end for r in present):
            continue
        if a is None or b is None:
            raise ValueError(f"missing rank at formal dispatch {step}")
        for name in (
            "bucket",
            "packed",
            "active_packed_requests",
            "dp_num_reqs",
            "packed_routes",
        ):
            if a[name] != b[name]:
                raise ValueError(f"rank disagreement on {name} at dispatch {step}")
        if a["dummy"] and b["dummy"]:
            continue
        l0, l1 = (
            r["dense_kv_head_tokens"] + r["sharded_kv_head_tokens"] for r in (a, b)
        )
        row = dict(
            dp_call=step,
            since_start_s=min(a["stamp"], b["stamp"]) - start,
            bucket=a["bucket"],
            packed=a["packed"],
            active_packed_requests=a["active_packed_requests"],
            rank0_rows=a["rows"],
            rank1_rows=b["rows"],
            scheduled_decode_tokens=a["scheduled_tokens"] + b["scheduled_tokens"],
            rank0_dense=a["dense_kv_head_tokens"],
            rank0_sharded=a["sharded_kv_head_tokens"],
            rank1_dense=b["dense_kv_head_tokens"],
            rank1_sharded=b["sharded_kv_head_tokens"],
            rank0_kv_head_tokens=l0,
            rank1_kv_head_tokens=l1,
            abs_delta=abs(l0 - l1),
            heavier_rank_kv_head_tokens=max(l0, l1),
        )
        for rank in range(2):
            for stage in ("replay", "replay_gap"):
                row[f"rank{rank}_{stage}_ms"] = graphs.get((rank, step, stage))
        rows.append(row)
    if not rows:
        raise ValueError("no paired formal decode records")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "kv-work.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    stages = {
        name: [row for row in rows if lo <= row["since_start_s"] < hi]
        for name, lo, hi in (("full", 0, float("inf")), ("20-40s", 20, 40))
    }
    summary = {}
    for name, group in stages.items():
        if group:
            summary[name] = dict(
                steps=len(group),
                abs_delta_sum=sum(row["abs_delta"] for row in group),
                mean_abs_delta=mean(row["abs_delta"] for row in group),
                mean_heavier_rank_load=mean(
                    row["heavier_rank_kv_head_tokens"] for row in group
                ),
                actual_packed_per_step=Counter(
                    row["active_packed_requests"] for row in group
                ),
                scheduled_decode_tokens=sum(
                    row["scheduled_decode_tokens"] for row in group
                ),
                paired_graph_timing_steps=sum(
                    row["rank0_replay_ms"] is not None
                    and row["rank1_replay_ms"] is not None
                    for row in group
                ),
            )
    (args.out / "kv-work-summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
