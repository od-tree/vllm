# SPDX-License-Identifier: Apache-2.0
"""Pair two frozen vLLM replays and reconstruct long-request timelines offline."""

import argparse
import ast
import csv
import json
import math
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import median

if __package__:
    from .replay_records import FROZEN_FIELDS, check_match, nearest_rank, read_index
else:
    from replay_records import FROZEN_FIELDS, check_match, nearest_rank, read_index

ROW_PATTERN = re.compile(r"frozen-(\d+)(?:-|$)")
WALL_PATTERN = re.compile(r"\b(\d\d-\d\d \d\d:\d\d:\d\d)\b")
SYNTHETIC_PATTERN = re.compile(
    r"synthetic_history rid=(\S+) prompt=(\d+) external=(\d+) "
    r"first_position=(\d+) preemptions=(\d+) replay_output=(\d+) "
    r"blocks=(\([^)]*\))"
)


def ms(delta):
    return round(delta * 1000, 3)


def stats(values):
    ordered = sorted(x for x in values if x is not None)
    if not ordered:
        return None
    return {
        "n": len(ordered),
        "p50": median(ordered),
        "p90": nearest_rank(ordered, 0.9),
    }


def read_requests(directory, *, allow_empty=False):
    requests = read_index(directory / "formal.jsonl")
    for index, row in requests.items():
        if not row["start"] <= row["first"] <= row["last"] <= row["end"]:
            raise ValueError(f"{directory}: invalid client timestamps for {index}")
        offsets = row.get("token_offsets_ms")
        if offsets is not None and len(offsets) != row["generated"]:
            raise ValueError(f"{directory}: incomplete token timestamps for {index}")
    if not requests and not allow_empty:
        raise ValueError(f"{directory}: empty replay")
    return requests


def read_events(directory):
    by_row = defaultdict(list)
    path = directory / "events.log"
    if not path.exists():
        return by_row
    for line in path.read_text().splitlines():
        wall_match = WALL_PATTERN.search(line)
        wall = wall_match[1] if wall_match else None
        if "HEADTP_ADMISSION " in line:
            raw = line.split("HEADTP_ADMISSION ", 1)[1]
            # Old logs can include Python's bare infinities in startup snapshots.
            event = ast.literal_eval(re.sub(r"\binf\b", "1e309", raw))
        elif match := SYNTHETIC_PATTERN.search(line):
            req, prompt, external, pos, preemptions, replay, blocks = match.groups()
            event = {
                "phase": "synthetic_history",
                "req": req,
                "prompt": int(prompt),
                "external": int(external),
                "first_position": int(pos),
                "preemptions": int(preemptions),
                "replay_output": int(replay),
                "blocks": ast.literal_eval(blocks),
            }
        else:
            continue
        if match := ROW_PATTERN.search(event["req"]):
            by_row[int(match[1])].append({**event, "wall_second": wall})
    return by_row


def feasibility(front):
    """Explain the feasibility of local and equal TP2 at a logged snapshot."""
    block, budget = front.get("block"), front.get("budget")
    free, capacity = front.get("free"), front.get("capacity")
    if not block or not budget or free is None or capacity is None:
        return None
    single = math.ceil(budget / block)
    split = math.ceil(budget / (2 * block))
    return {
        "local_pages_required": single,
        "tp2_pages_required_per_rank": split,
        "local_page_feasible_ranks": [
            r
            for r, (f, c) in enumerate(zip(free, capacity, strict=True))
            if f >= single and (c < 0 or c >= single)
        ],
        "tp2_page_and_slot_eligible_ranks": [
            r
            for r, (f, c, available) in enumerate(
                zip(free, capacity, front["availability"], strict=True)
            )
            if available and f >= split and (c < 0 or c >= split)
        ],
        "split_widths_considered": list(front.get("sizes", ())),
    }


def wall_delta(front, other):
    if not front or not other:
        return None
    a = datetime.strptime("2000-" + front, "%Y-%m-%d %H:%M:%S")
    b = datetime.strptime("2000-" + other, "%Y-%m-%d %H:%M:%S")
    seconds = (b - a).total_seconds()
    if seconds < -86400:
        seconds += 366 * 86400
    return int(seconds)


def request_view(row, events, epoch):
    # HTTP request IDs are reused in warmup. Join to the full internal ID
    # after selecting the frontend event inside this request's client lifetime.
    fronts = [
        e
        for e in events
        if e["phase"] == "frontend" and row["start"] <= e["monotonic"] <= row["first"]
    ]
    if len(fronts) > 1:
        raise ValueError(f"Ambiguous frontend events for row {row['row']}")
    front = fronts[0] if fronts else None
    linked = [e for e in events if front and e["req"] == front["req"]]
    offer = next((e for e in linked if e["phase"] == "offer"), None)
    admitted = next((e for e in linked if e["phase"] == "admitted"), None)
    synth = next((e for e in linked if e["phase"] == "synthetic_history"), None)
    gaps = [
        b - a
        for a, b in zip(
            row.get("token_offsets_ms", ()), row.get("token_offsets_ms", ())[1:]
        )
    ]
    result = {
        "send_lateness_ms": ms(row["start"] - row["scheduled"]),
        "ttft_ms": ms(row["first"] - row["start"]),
        "tpot_ms": ms((row["last"] - row["first"]) / (row["generated"] - 1))
        if row["generated"] > 1
        else None,
        "tpot_exact_ms": (row["last"] - row["first"]) * 1000 / (row["generated"] - 1)
        if row["generated"] > 1
        else None,
        "end_to_end_ms": ms(row["end"] - row["start"]),
        "first_s": round(row["first"] - epoch, 6),
        "last_s": round(row["last"] - epoch, 6),
        "token_gap_ms": stats(gaps),
        "token_gaps_over_50ms": sum(g > 50 for g in gaps) if gaps else None,
        "owner": front.get("owner") if front else None,
        "proposed_members": front.get("members") if front else None,
        "admitted_members": admitted.get("members") if admitted else None,
        "route_feasibility": feasibility(front) if front else None,
        "send_to_frontend_ms": ms(front["monotonic"] - row["start"]) if front else None,
        "frontend_to_first_ms": ms(row["first"] - front["monotonic"])
        if front
        else None,
        "frontend_to_offer_ms": ms(offer["monotonic"] - front["monotonic"])
        if offer
        else None,
        "offer_to_admitted_ms": ms(admitted["monotonic"] - offer["monotonic"])
        if offer and admitted
        else None,
        "frontend_to_synthetic_rounded_s": wall_delta(
            front["wall_second"], synth["wall_second"]
        )
        if synth
        else None,
        "events": linked,
    }
    return result


def summarize(pairs, mode, thresholds):
    values = [p[mode] for p in pairs]
    tpot = [v["tpot_exact_ms"] for v in values if v.get("tpot_exact_ms") is not None]
    return {
        "requests": len(values),
        "ttft_ms": stats([v.get("ttft_ms") for v in values]),
        "tpot_ms": stats(tpot),
        "tpot_denominator": len(tpot),
        "pass_counts": {t: sum(x <= t for x in tpot) for t in thresholds},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="directory containing formal.jsonl")
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plan", type=Path, help="optional authoritative frozen plan")
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="use --plan as the denominator and label missing completions",
    )
    parser.add_argument("--long-min", type=int, default=65536)
    parser.add_argument("--window-s", type=float, default=10)
    parser.add_argument(
        "--thresholds", nargs="+", type=float, default=[20, 25, 30, 40, 50]
    )
    args = parser.parse_args()
    if args.window_s <= 0 or args.long_min < 0:
        parser.error("expected positive window size and nonnegative length cutoff")
    if args.allow_incomplete and args.plan is None:
        parser.error("--allow-incomplete requires the authoritative --plan")
    arms = {
        name: read_requests(getattr(args, name), allow_empty=args.allow_incomplete)
        for name in ("baseline", "candidate")
    }
    expected = read_index(args.plan) if args.plan else arms["baseline"]
    if not expected:
        raise ValueError("The frozen plan is empty")
    for name, rows in arms.items():
        if rows.keys() - expected.keys():
            raise ValueError(f"{name}: completed rows are absent from the frozen plan")
        if not args.allow_incomplete and rows.keys() != expected.keys():
            raise ValueError(f"{name}: completed rows differ from the frozen plan")

    events = {name: read_events(getattr(args, name)) for name in arms}
    epochs = {
        name: min(
            (
                r["scheduled"] - (r["arrival_s"] if args.allow_incomplete else 0)
                for r in rows.values()
            ),
            default=None,
        )
        for name, rows in arms.items()
    }
    paired = []
    for index, row in sorted(expected.items()):
        inputs = {k: row[k] for k in FROZEN_FIELDS}
        item = {"row": index, **inputs, "long": row["n"] >= args.long_min}
        for name, rows in arms.items():
            if index not in rows:
                item[name] = {"status": "no_completed_record"}
                continue
            actual = rows[index]
            check_match(actual, row)
            item[name] = request_view(actual, events[name][index], epochs[name])
            if args.allow_incomplete:
                item[name]["status"] = "completed"
        for key in ("ttft_ms", "tpot_ms", "end_to_end_ms"):
            a, b = (item[n].get(key) for n in arms)
            item[f"delta_{key}"] = (
                round(b - a, 3) if a is not None and b is not None else None
            )
        paired.append(item)

    groups = defaultdict(list)
    for item in paired:
        cohort = "long" if item["long"] else "short"
        start = math.floor(item["arrival_s"] / args.window_s) * args.window_s
        for name in ("all", cohort, f"{cohort}@{start:g}s"):
            groups[name].append(item)
    summaries = {}
    for group, items in groups.items():
        summaries[group] = {n: summarize(items, n, args.thresholds) for n in arms}
        if args.allow_incomplete:
            for name in arms:
                summary = summaries[group][name]
                summary["completed"] = sum(
                    item[name]["status"] == "completed" for item in items
                )
                summary["planned_pass_fraction"] = {
                    threshold: count / len(items)
                    for threshold, count in summary["pass_counts"].items()
                }
        transitions = {}
        for threshold in args.thresholds:
            gains = losses = 0
            for item in items:
                a, b = (item[n].get("tpot_exact_ms") for n in arms)
                if a is not None and b is not None:
                    gains += b <= threshold < a
                    losses += a <= threshold < b
            transitions[threshold] = {"new_pass": gains, "new_fail": losses}
        summaries[group]["slo_transitions"] = transitions

    args.out.mkdir(parents=True, exist_ok=True)

    def dump(name, value):
        (args.out / name).write_text(json.dumps(value, indent=2) + "\n")

    dump("cohorts.json", summaries)
    dump("long-timelines.json", [p for p in paired if p["long"]])
    fields = (
        "send_lateness_ms",
        "ttft_ms",
        "tpot_ms",
        "end_to_end_ms",
        "first_s",
        "last_s",
        "owner",
        "proposed_members",
        "admitted_members",
        "frontend_to_first_ms",
    )
    if args.allow_incomplete:
        fields += ("status",)
    with (args.out / "paired-requests.csv").open("w", newline="") as stream:
        keys = ["row", *FROZEN_FIELDS, "long"]
        columns = keys + [f"{n}_{k}" for n in arms for k in fields]
        columns += ["delta_ttft_ms", "delta_tpot_ms", "delta_end_to_end_ms"]
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for item in paired:
            flat = {k: item[k] for k in keys}
            flat.update({f"{n}_{k}": item[n].get(k) for n in arms for k in fields})
            flat.update({k: v for k, v in item.items() if k.startswith("delta_")})
            writer.writerow(flat)


if __name__ == "__main__":
    main()
