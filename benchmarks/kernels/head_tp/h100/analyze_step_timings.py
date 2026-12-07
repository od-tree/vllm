# SPDX-License-Identifier: Apache-2.0
"""Join recorded graph steps, host phases, and optional serving replay data."""

import argparse
import csv
import gzip
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

if __package__:
    from .replay_records import nearest_rank
else:
    from replay_records import nearest_rank

GPU = {"kernel", "gpu_memcpy", "gpu_memset"}
RANK = re.compile(r"^dp(\d+)_|_rank_(\d+)\.")
SHAPE = re.compile(r"profile.replay:r\d+:b(\d+):n(\d+):p([01]):l(\d+)")
NANO_SHAPE = re.compile(r"actual_master_bs=(\d+),master_bs=(\d+),actual_attn_bs=(\d+)")
MODES = {
    "dp": "DP2",
    "head": "Head-TP",
    "nano": "NanoCP",
    "k1": "Head-TP K1",
    "k4": "Head-TP K4",
}


def union_us(events):
    total = 0.0
    end = -math.inf
    for left, duration in sorted((e["ts"], e["dur"]) for e in events):
        right = left + duration
        total += max(0, right - max(left, end))
        end = max(end, right)
    return total


def family(name):
    name = name.lower()
    if "flash" in name and "combine" in name:
        return "fa_combine"
    if "flash" in name and ("forward" in name or "fwd" in name):
        return "fa_forward"
    if "causal_conv" in name or "conv_update" in name:
        return "gdn_conv"
    if any(s in name for s in ("gated_delta", "delta_update", "fused_sigmoid_gating")):
        return "gdn_recurrent"
    if "deep_ep" in name or "deepep" in name:
        return "deepep"
    if "dlslime" in name and ("alltoall" in name or "all_to_all" in name):
        return "sp_transport"
    if "nccl" in name or "nvshmem" in name:
        return "collective"
    if "deep_gemm" in name and re.search(r"gemmtype\)[25]\b", name):
        return "expert_gemm"
    if any(s in name for s in ("gemm", "nvjet", "matmul")):
        return "other_gemm"
    return "other"


def graph_records(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as stream:
        events = json.load(stream)["traceEvents"]
    nodes = defaultdict(list)
    launches = []
    labels = defaultdict(list)
    for event in events:
        if event.get("ph") != "X":
            continue
        category = event.get("cat")
        corr = event.get("args", {}).get("correlation")
        name = event["name"]
        if category in GPU and corr is not None:
            nodes[corr].append(event)
        elif category == "cuda_runtime" and name.startswith("cudaGraphLaunch"):
            launches.append(event)
        elif category == "user_annotation" and name.startswith(
            ("profile.replay:", "nanodeploy.graph.replay[")
        ):
            labels[event["pid"], event["tid"]].append(event)
    graphs = []
    seen_launches = set()
    for launch in sorted(launches, key=lambda e: e["ts"]):
        correlation = launch.get("args", {}).get("correlation")
        if correlation is None or correlation in seen_launches:
            raise ValueError(
                f"{path}: missing or ambiguous graph launch correlation ID"
            )
        seen_launches.add(correlation)
        children = nodes.get(correlation)
        if not children:
            continue
        first = min(e["ts"] for e in children)
        last = max(e["ts"] + e["dur"] for e in children)
        shape = next(
            (
                e["name"]
                for e in labels[launch["pid"], launch["tid"]]
                if e["ts"] <= launch["ts"] <= e["ts"] + e["dur"]
            ),
            "",
        )
        groups = defaultdict(list)
        for event in children:
            if event["cat"] == "kernel":
                groups[family(event["name"])].append(event)
        row = {
            "graph_begin_us": first,
            "graph_end_us": last,
            "graph_us": last - first,
            "graph_active_us": union_us(children),
            "shape": shape,
        }
        if match := SHAPE.fullmatch(shape):
            keys = ("bucket", "rows", "packed", "max_kv")
            row.update(zip(keys, map(int, match.groups()), strict=True))
        elif match := NANO_SHAPE.search(shape):
            keys = ("rows", "bucket", "attention_rows")
            row.update(zip(keys, map(int, match.groups()), strict=True))
        row.update({f"{key}_us": union_us(items) for key, items in groups.items()})
        graphs.append(row)
    return graphs


def read_run(label, root):
    gaps = json.loads((root / "gap-timeline.json").read_text())
    if not gaps["gaps"]:
        raise ValueError(f"No graph gaps in {root}")
    fixtures = []
    graphs = {}
    for mode in sorted({r["mode"] for r in gaps["gaps"]}):
        directory = root / "live" / f"full-{mode}"
        fixtures.append(json.loads((directory / "fixture.json").read_text()))
        for path in sorted((directory / "trace").glob("*.pt.trace.json*")):
            match = RANK.search(path.name)
            if match is None:
                raise ValueError(f"Cannot identify rank in {path}")
            rank = int(next(x for x in match.groups() if x is not None))
            if (mode, rank) in graphs:
                raise ValueError(f"{directory}: multiple trace files for rank {rank}")
            records = graph_records(path)
            if len(records) != gaps["trace_counts"][f"{mode}/{rank}"]:
                raise ValueError(
                    f"{path}: trace coverage does not match the gap timeline"
                )
            graphs[mode, rank] = records

    output = []
    for gap in gaps["gaps"]:
        mode, rank, index = gap["mode"], gap["rank"], gap["gap_index"]
        records = graphs.get((mode, rank), [])
        if not 0 <= index < len(records) - 1:
            raise ValueError(f"{root}: missing replay interval {mode}/{rank}/{index}")
        first, following = records[index : index + 2]
        measured_gap = following["graph_begin_us"] - first["graph_end_us"]
        if abs(measured_gap - gap["gap_us"]) > 0.1:
            where = f"{label}/{mode}/{rank}/{index}"
            raise ValueError(f"Graph/gap order mismatch for {where}")
        kind = gap["kind"]
        if mode == "k4":
            kind = "reuse" if gap["next_reused"] else "refresh"
        row = {
            "run": label,
            "mode": MODES.get(mode, mode),
            "rank": rank,
            "trace_step": index,
            "gap_kind": kind,
            "period_us": following["graph_begin_us"] - first["graph_begin_us"],
            **first,
        }
        row.update(
            {
                k: v
                for k, v in gap.items()
                if k.endswith("_us") and isinstance(v, (int, float))
            }
        )
        output.append(row)
    return fixtures, output


def write_csv(out, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    by_group = defaultdict(list)
    for row in rows:
        key = (row["run"], row["mode"], row["rank"])
        by_group[(*key, "all")].append(row)
        by_group[(*key, row["gap_kind"])].append(row)
    output = []
    for (run, mode, rank, kind), values in by_group.items():
        row = dict(run=run, mode=mode, rank=rank, gap_kind=kind, steps=len(values))
        metrics = {k for value in values for k in value if k.endswith("_us")}
        for metric in sorted(metrics):
            if metric in ("graph_begin_us", "graph_end_us"):
                continue
            samples = [item[metric] / 1000 for item in values if metric in item]
            name = metric.removesuffix("_us")
            row[f"{name}_observations"] = len(samples)
            row[f"{name}_mean_ms"] = mean(samples)
            row[f"{name}_p50_ms"] = median(samples)
            row[f"{name}_p90_ms"] = nearest_rank(samples, 0.9)
        output.append(row)
    return output


def summarize_replay(path):
    """Compare request-visible phases using previously verified paired inputs."""
    by_rate = defaultdict(list)
    with path.open() as stream:
        for row in csv.DictReader(stream):
            by_rate[int(row["rps"])].append(row)
    output = []
    for rate, rows in sorted(by_rate.items()):
        if len(rows) != len({r["row"] for r in rows}):
            raise ValueError(f"Duplicate paired request at {rate} req/s")
        for cohort in ("all", "short", "long"):
            selected = [r for r in rows if cohort == "all" or r["cohort"] == cohort]
            if not selected:
                continue
            data = dict(rps=rate, cohort=cohort, requests=len(selected))
            for metric in ("pre_first_s", "after_first_s", "e2e_s", "tpot_ms"):
                head = [float(r[f"head_{metric}"]) for r in selected]
                nano = [float(r[f"nano_{metric}"]) for r in selected]
                data[f"head_mean_{metric}"] = mean(head)
                data[f"nano_mean_{metric}"] = mean(nano)
                data[f"head_p90_{metric}"] = nearest_rank(head, 0.9)
                data[f"nano_p90_{metric}"] = nearest_rank(nano, 0.9)
                data[f"mean_head_minus_nano_{metric}"] = mean(
                    a - b for a, b in zip(head, nano, strict=True)
                )
                if metric == "tpot_ms":
                    for limit in (20, 25, 30, 40, 50):
                        nano_pass = sum(x <= limit for x in nano)
                        head_pass = sum(x <= limit for x in head)
                        data[f"net_nano_pass_{limit}ms"] = nano_pass - head_pass
            output.append(data)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        nargs=2,
        action="append",
        required=True,
        metavar=("LABEL", "EXPORTED_RUN_DIR"),
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--paired-csv", type=Path)
    args = parser.parse_args()
    fixtures, rows = [], []
    for name, path in args.run:
        plans, steps = read_run(name, Path(path))
        fixtures.extend(plans)
        rows.extend(steps)
    if any(plan != fixtures[0] for plan in fixtures[1:]):
        raise ValueError("Matched timing comparison requires identical fixtures")
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "joined-steps.csv", rows)
    stats = summarize(rows)
    write_csv(args.out / "stage-summary.csv", stats)
    if args.paired_csv:
        replay = summarize_replay(args.paired_csv)
        write_csv(args.out / "replay-phase-summary.csv", replay)
    print(f"Matched {len(rows)} rank-local graph intervals in {len(fixtures)} arms.")
    for v in stats:
        print(
            v["run"],
            v["mode"],
            v["rank"],
            v["gap_kind"],
            v["steps"],
            *(round(v[f"{n}_p50_ms"], 3) for n in ("graph", "gap", "period")),
        )


if __name__ == "__main__":
    main()
