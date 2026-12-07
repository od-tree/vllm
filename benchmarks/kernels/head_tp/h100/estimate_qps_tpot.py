# SPDX-License-Identifier: Apache-2.0
"""Estimate offered KV load and interpolate request TPOT from matched replays."""

import argparse
import json
import math
from bisect import bisect_left
from pathlib import Path
from statistics import median

MATCH_FIELDS = ("n", "generated", "prompt_sha256")


def positive(value):
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise argparse.ArgumentTypeError("Expected a finite positive number")
    return result


def read_anchor(path, rate, plan, reference_rate):
    seen = set()
    delays = []
    total_rows = 0
    with path.open() as records:
        for line in records:
            row = json.loads(line)
            total_rows += 1
            index = row["row"]
            if index not in plan:
                continue
            if index in seen:
                raise ValueError(f"{path}: duplicate planned row {index}")
            seen.add(index)
            expected = plan[index]
            if any(row[field] != expected[field] for field in MATCH_FIELDS):
                raise ValueError(
                    f"{path}: input or output budget mismatch at row {index}"
                )
            if not math.isclose(
                row["arrival_s"] * rate,
                expected["arrival_s"] * reference_rate,
                rel_tol=1e-9,
                abs_tol=1e-8,
            ):
                raise ValueError(f"{path}: arrival sequence mismatch at row {index}")
            if row["generated"] > 1:
                elapsed = row["last"] - row["first"]
                if elapsed < 0 or not math.isfinite(elapsed):
                    raise ValueError(f"{path}: invalid token timing at row {index}")
                delays.append(1000 * elapsed / (row["generated"] - 1))
    if seen != plan.keys() or not delays:
        raise ValueError(f"{path}: incomplete matching replay")
    delays.sort()
    return {
        "path": str(path),
        "matching_requests": len(seen),
        "other_requests_in_replay": total_rows - len(seen),
        "tpot_p50_ms": median(delays),
        "tpot_p90_ms": delays[math.ceil(0.9 * len(delays)) - 1],
    }


def estimate(rates, anchors, query):
    right = bisect_left(rates, query)
    fields = ("tpot_p50_ms", "tpot_p90_ms")
    if right < len(rates) and rates[right] == query:
        return {**{k: anchors[query][k] for k in fields}, "method": "measured_anchor"}
    if right == 0 or right == len(rates):
        return {**dict.fromkeys(fields), "method": "outside_anchor_range"}
    lo, hi = rates[right - 1 : right + 1]
    weight = (query - lo) / (hi - lo)
    return {
        **{k: (1 - weight) * anchors[lo][k] + weight * anchors[hi][k] for k in fields},
        "method": "linear_interpolation",
        "anchor_qps": [lo, hi],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--kv-summary", required=True, type=Path)
    parser.add_argument("--reference-qps", required=True, type=positive)
    parser.add_argument(
        "--anchor", required=True, action="append", nargs=2, metavar=("QPS", "JSONL")
    )
    parser.add_argument("--qps", required=True, nargs="+", type=positive)
    parser.add_argument("--step-target-ms", type=positive, default=50)
    args = parser.parse_args()

    try:
        records = json.loads(args.plan.read_text())
        plan = {row["row"]: row for row in records}
        if not plan or len(plan) != len(records):
            raise ValueError("The frozen plan is empty or has duplicate rows")
        kv = json.loads(args.kv_summary.read_text())
        total = kv["total"]
        budget = sum(row["generated"] for row in records)
        context_tokens = sum(
            row["n"] * row["generated"] + row["generated"] * (row["generated"] - 1) // 2
            for row in records
        )
        if (
            total["requests"] != len(plan)
            or total["output_tokens"] != budget
            or total["context_tokens_scanned_per_full_layer"] != context_tokens
            or total["kv_read_bytes"]
            != context_tokens * kv["model"]["kv_bytes_per_token_all_full_layers"]
        ):
            raise ValueError("The KV summary does not match the replay totals")
        anchors = {}
        for rate, path in args.anchor:
            qps = positive(rate)
            if qps in anchors:
                raise ValueError(f"Duplicate anchor at {qps:g} QPS")
            anchors[qps] = read_anchor(Path(path), qps, plan, args.reference_qps)
        rates = sorted(anchors)
    except (ValueError, KeyError, OSError, argparse.ArgumentTypeError) as exc:
        parser.error(str(exc))

    mean_bytes = total["kv_read_bytes"] / len(plan)
    mean_outputs = budget / len(plan)
    mean_decode_intervals = sum(max(row["generated"] - 1, 0) for row in records) / len(
        plan
    )
    result = {
        "requests": len(plan),
        "mean_kv_bytes_per_request": mean_bytes,
        "mean_output_tokens_per_request": mean_outputs,
        "step_target_ms": args.step_target_ms,
        "anchors": anchors,
        "estimates": [
            {
                "qps": q,
                "offered_logical_kv_tb_per_s": q * mean_bytes / 1e12,
                "offered_output_tokens_per_s": q * mean_outputs,
                "mean_active_at_uniform_step_target": q
                * mean_decode_intervals
                * args.step_target_ms
                / 1000,
                **estimate(rates, anchors, q),
            }
            for q in sorted(set(args.qps))
        ],
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
