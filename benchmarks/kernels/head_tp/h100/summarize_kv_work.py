# SPDX-License-Identifier: Apache-2.0
"""Join workers' uniform-decode KV-work records by DP dispatch ID."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean


def world_size(directory):
    sizes = set()
    for path in directory.glob("kv-work-rank-*.done"):
        if contents := path.read_text().strip():
            sizes.add(json.loads(contents)["world_size"])
    if len(sizes) > 1:
        raise ValueError("ranks recorded different DP world sizes")
    size = sizes.pop() if sizes else 2
    if size < 2:
        raise ValueError("KV work profiling requires at least two ranks")
    return size


def load_rank(directory, rank, size):
    marker = directory / f"kv-work-rank-{rank}.done"
    if not marker.is_file():
        raise ValueError(f"rank {rank} has no clean-close marker")
    contents = marker.read_text().strip()
    metadata = json.loads(contents) if contents else None
    rows = {}
    with (directory / f"kv-work-rank-{rank}.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["rank"] != rank or row["step"] in rows:
                raise ValueError(f"wrong rank or duplicate dispatch: {row}")
            rows[row["step"]] = row
    if metadata is not None and (
        metadata.get("version") != 1
        or metadata.get("rank") != rank
        or metadata.get("world_size") != size
        or metadata.get("records") != len(rows)
    ):
        raise ValueError(f"rank {rank} does not match its clean-close marker")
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
    size = world_size(args.profile)
    workers = [load_rank(args.profile, rank, size) for rank in range(size)]
    graphs = load_graphs(args.graph_profile)
    rows = []
    for step in sorted({step for worker in workers for step in worker}):
        present = [worker[step] for worker in workers if step in worker]
        if not any(start <= r["stamp"] <= end for r in present):
            continue
        if len(present) != size:
            raise ValueError(f"missing rank at formal dispatch {step}")
        first = present[0]
        for name in (
            "bucket",
            "packed",
            "active_packed_requests",
            "dp_num_reqs",
            "packed_routes",
        ):
            if any(first[name] != r[name] for r in present[1:]):
                raise ValueError(f"rank disagreement on {name} at dispatch {step}")
        if all(r["dummy"] for r in present):
            continue
        loads = [
            r["dense_kv_head_tokens"] + r["sharded_kv_head_tokens"] for r in present
        ]
        row = dict(
            dp_call=step,
            since_start_s=min(r["stamp"] for r in present) - start,
            bucket=first["bucket"],
            packed=first["packed"],
            active_packed_requests=first["active_packed_requests"],
        )
        row.update({f"rank{rank}_rows": r["rows"] for rank, r in enumerate(present)})
        row["scheduled_decode_tokens"] = sum(r["scheduled_tokens"] for r in present)
        for rank, r in enumerate(present):
            row[f"rank{rank}_dense"] = r["dense_kv_head_tokens"]
            row[f"rank{rank}_sharded"] = r["sharded_kv_head_tokens"]
        row.update(
            {f"rank{rank}_kv_head_tokens": load for rank, load in enumerate(loads)}
        )
        row["abs_delta"] = max(loads) - min(loads)
        row["heavier_rank_kv_head_tokens"] = max(loads)
        for rank in range(size):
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
                    all(
                        row[f"rank{rank}_replay_ms"] is not None for rank in range(size)
                    )
                    for row in group
                ),
            )
    (args.out / "kv-work-summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
