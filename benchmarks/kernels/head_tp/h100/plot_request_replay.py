# SPDX-License-Identifier: Apache-2.0
"""Plot replay occupancy, observed dispatch cadence, and long-request overlap."""

import argparse
import csv
import json
import math
import re
from bisect import bisect_right
from pathlib import Path

import matplotlib
import numpy as np

if __package__:
    from .analyze_request_replay import read_events, read_requests, request_view
    from .replay_records import check_match
else:
    from analyze_request_replay import read_events, read_requests, request_view
    from replay_records import check_match


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

K4 = re.compile(
    r"headtp_window rank=(\d+) calls=(\d+) reused=(\d+).*?monotonic=([\d.]+)"
)
COLORS = ("#245b9e", "#b85224")


def load_run(directory, long_min):
    requests = read_requests(directory)
    events = read_events(directory)
    origin = min(r["scheduled"] for r in requests.values())
    focused = {}
    snapshot = []
    for row, r in requests.items():
        if r["n"] < long_min:
            continue
        data = request_view(r, events[row], origin)
        front = next((e for e in data["events"] if e["phase"] == "frontend"), None)
        if front and "lb" in front:
            snapshot.append((front["monotonic"] - origin, [x[1] for x in front["lb"]]))
        focused[row] = data

    points = {}
    path = directory / "events.log"
    if path.exists():
        for line in path.read_text().splitlines():
            if match := K4.search(line):
                rank, calls, reused, stamp = match.groups()
                t = float(stamp) - origin
                if t >= 0:
                    points.setdefault(int(rank), []).append(
                        (t, int(calls), int(reused))
                    )
    for series in points.values():
        series.sort()
    return requests, origin, focused, sorted(snapshot), points


def activity(requests, origin, times, focused, full_attention_group, dp_size):
    def cumulative(key):
        arrivals = sorted(x[key] - origin for x in requests.values())
        return np.array([bisect_right(arrivals, t) for t in times])

    sent, first, ended = (cumulative(k) for k in ("start", "first", "end"))
    long_context = np.zeros((len(times), dp_size))
    unknown_long = np.zeros(len(times), dtype=int)
    for row, info in focused.items():
        r = requests[row]
        visible = (times >= r["first"] - origin) & (times < r["end"] - origin)
        admitted = next((e for e in info["events"] if e["phase"] == "admitted"), None)
        members = info["admitted_members"]
        synthetic = next(
            (e for e in info["events"] if e["phase"] == "synthetic_history"), None
        )
        blocks = synthetic["blocks"] if synthetic else ()
        dense_history = (
            full_attention_group is not None
            and -len(blocks) <= full_attention_group < len(blocks)
            and blocks[full_attention_group] > 0
        )
        if members:
            counts = admitted.get("counts") or (1,) * len(members)
        elif info["owner"] is not None and (
            dense_history
            or (info["proposed_members"] and len(info["proposed_members"]) == 1)
        ):
            members, counts = (info["owner"],), (1,)
        else:
            unknown_long[visible] += 1
            continue
        for rank, count in zip(members, counts, strict=True):
            if not 0 <= rank < dp_size:
                raise ValueError(
                    f"Observed rank {rank} is outside the declared DP size"
                )
            long_context[visible, rank] += r["n"] * count / sum(counts)
    return sent - first, first - ended, ended, long_context, unknown_long


def estimate_kv_imbalance(run, start, end, full_attention_group, dp_size):
    """Integrate visible long-request context at sampled dispatch cadence."""
    requests, origin, focused, _, counters = run
    rank_zero = counters.get(0, [])
    if len(rank_zero) < 2 or start >= end:
        return None
    edges = {start, end}
    for row in focused:
        for key in ("first", "end"):
            t = requests[row][key] - origin
            if start < t < end:
                edges.add(t)
    edges.update(t for t, _, _ in rank_zero if start < t < end)
    boundaries = np.array(sorted(edges))
    left, right = boundaries[:-1], boundaries[1:]
    midpoint = (left + right) / 2
    _, _, _, loads, unknown = activity(
        requests, origin, midpoint, focused, full_attention_group, dp_size
    )
    estimates = np.zeros_like(midpoint)
    for (a, n0, _), (b, n1, _) in zip(rank_zero, rank_zero[1:]):
        if b > a and n1 > n0:
            mask = (a <= midpoint) & (midpoint < b)
            estimates[mask] = (right[mask] - left[mask]) * (n1 - n0) / (b - a)
    steps = float(estimates.sum())
    if steps == 0:
        return None
    peak = loads.max(axis=1)
    abs_delta = peak - loads.min(axis=1)
    cumulative = float(estimates @ abs_delta)
    return {
        "window_s": [start, end],
        "estimated_dispatch_calls": steps,
        "absolute_kv_token_equivalent_step_sum": cumulative,
        "signed_kv_token_equivalent_step_sum": (
            float(estimates @ (loads[:, 0] - loads[:, 1])) if dp_size == 2 else None
        ),
        "mean_absolute_gap_per_call": cumulative / steps,
        "peak_absolute_gap": float(abs_delta[estimates > 0].max()),
        "mean_heavier_rank_load_per_call": float(estimates @ peak) / steps,
        "mean_total_load_per_call": float(estimates @ loads.sum(axis=1)) / steps,
        "estimated_calls_with_unresolved_long_placement": float(
            estimates @ (unknown > 0)
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--labels", nargs=2, default=("Baseline", "Candidate"))
    parser.add_argument(
        "--focus", nargs="+", type=int, help="rows to show in the Gantt panel"
    )
    parser.add_argument("--dp-size", type=int, default=2)
    parser.add_argument("--long-min", type=int, default=65536)
    parser.add_argument("--sample-s", type=float, default=0.1)
    parser.add_argument(
        "--full-attention-group",
        type=int,
        help="full-attention group index in synthetic-history block logs",
    )
    args = parser.parse_args()
    if args.sample_s <= 0 or not np.isfinite(args.sample_s):
        parser.error("--sample-s must be finite and positive")
    runs = [load_run(p, args.long_min) for p in (args.baseline, args.candidate)]
    left, right = runs[0][0], runs[1][0]
    if args.dp_size < 2:
        parser.error("--dp-size must be at least two")
    if left.keys() != right.keys():
        raise ValueError("Runs must have the same completed rows")
    for row, frozen in left.items():
        check_match(right[row], frozen)
    styles = ("-", "--", "-.", ":")
    focus = args.focus or sorted(runs[0][2], key=lambda n: -left[n]["n"])[:6]
    if any(row not in runs[0][2] for row in focus):
        parser.error("--focus rows must be present and meet the long-request cutoff")

    duration = max(
        max(r["end"] for r in rows.values()) - origin for rows, origin, *_ in runs
    )
    last_arrival = max(r["arrival_s"] for r in left.values())
    times = np.arange(0, duration + args.sample_s, args.sample_s)
    fig, ax = plt.subplots(
        5,
        1,
        figsize=(13, 15),
        sharex=True,
        gridspec_kw={"height_ratios": [1.1, 1, 1.25, 1, 1.65]},
        layout="constrained",
    )
    fig.suptitle("Frozen replay execution timeline", fontsize=17)
    args.out.mkdir(parents=True, exist_ok=True)
    metrics = {}
    rows_csv = []
    dispatch_csv = []
    for i, (label, data) in enumerate(zip(args.labels, runs, strict=True)):
        rows, origin, focused, snapshots, counters = data
        color = COLORS[i]
        waiting, active, done, long_load, unknown = activity(
            rows, origin, times, focused, args.full_attention_group, args.dp_size
        )
        finish = max(r["end"] for r in rows.values()) - origin
        metrics[label] = {
            "finish_s": finish,
            "sampled_peak_active": int(active.max()),
            "sampled_peak_before_first": int(waiting.max()),
            "max_unresolved_visible_long_requests": int(unknown.max()),
        }
        rows_csv.extend(
            zip(
                [label] * len(times),
                times,
                waiting,
                active,
                done,
                *long_load.T,
                unknown,
                strict=True,
            )
        )
        ax[0].plot(times, active, color=color, label=f"{label} after first token")
        ax[0].plot(
            times, waiting, "--", color=color, label=f"{label} awaiting first token"
        )
        if snapshots:
            x, y = zip(*snapshots, strict=True)
            for rank in range(args.dp_size):
                style = styles[rank % len(styles)]
                ax[1].plot(
                    x,
                    [v[rank] if rank < len(v) else math.nan for v in y],
                    style,
                    marker=".",
                    color=color,
                    label=f"{label} rank {rank}",
                )
        for rank in range(args.dp_size):
            style = styles[rank % len(styles)]
            ax[2].plot(
                times,
                long_load[:, rank] / 1e6,
                style,
                color=color,
                label=f"{label} rank {rank}",
            )
        for rank, samples in counters.items():
            for (t0, n0, k0), (t1, n1, k1) in zip(samples, samples[1:]):
                if t1 <= t0 or n1 <= n0:
                    continue
                calls, reuse_rate = (n1 - n0) / (t1 - t0), (k1 - k0) / (n1 - n0)
                dispatch_csv.append((label, rank, t0, t1, n1 - n0, calls, reuse_rate))
                if rank == 0:
                    ax[3].plot(
                        (t0, t1),
                        (calls, calls),
                        color=color,
                        label=label if (t0, n0, k0) == samples[0] else None,
                    )
        for index, row in enumerate(focus):
            r = rows[row]
            sent, first, end = (r[k] - origin for k in ("start", "first", "end"))
            y = index * 2.5 + i * 0.85
            ax[4].barh(y, first - sent, left=sent, height=0.7, color=color, alpha=0.25)
            ax[4].barh(y, end - first, left=first, height=0.7, color=color)
        for panel in ax:
            panel.axvline(finish, color=color, linestyle=":", alpha=0.45)
    ax[4].set_yticks(
        [i * 2.5 + 0.425 for i in range(len(focus))],
        [f"{n}  ({left[n]['n'] / 1000:.0f}K)" for n in focus],
    )
    ax[4].invert_yaxis()
    ax[4].set_title(
        f"Long requests   {args.labels[0]} above {args.labels[1]}   "
        "Light bars await first token"
    )
    ax[4].set_xlabel(
        "Seconds since first scheduled arrival   Gray line marks last scheduled arrival"
    )
    titles = (
        "Client-visible occupancy",
        "Engine running requests at long arrivals",
        "Visible long-request prompt load by rank",
        "Rank 0 dispatch cadence from K4 counters",
    )
    units = (
        "Requests",
        "Requests",
        "Million prompt-token equivalents",
        "Dispatch calls/s",
    )
    for i, panel in enumerate(ax):
        if i < len(titles):
            panel.set(title=titles[i], ylabel=units[i])
            if panel.get_legend_handles_labels()[0]:
                panel.legend(loc="upper left", ncols=2, fontsize=8)
        panel.axvline(last_arrival, color="#606060", linewidth=1, alpha=0.65)
        panel.grid(axis="x", alpha=0.2)
        panel.set_xlim(0, duration + 0.5)
    fig.savefig(args.out / "replay-state.png", dpi=160)
    plt.close(fig)

    for filename, header, records in (
        (
            "occupancy.csv",
            (
                "run",
                "time_s",
                "awaiting_first",
                "visible_decode",
                "completed",
                *(f"long_prompt_rank{rank}" for rank in range(args.dp_size)),
                "unresolved_visible_long",
            ),
            rows_csv,
        ),
        (
            "dispatch-intervals.csv",
            (
                "run",
                "rank",
                "start_s",
                "end_s",
                "calls",
                "calls_per_second",
                "reuse_fraction",
            ),
            dispatch_csv,
        ),
    ):
        with (args.out / filename).open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(records)
    (args.out / "plot-summary.json").write_text(json.dumps(metrics, indent=2) + "\n")
    rank_zero = [run[-1].get(0, []) for run in runs]
    if all(len(series) >= 2 for series in rank_zero):
        start = max(series[0][0] for series in rank_zero)
        end = min(series[-1][0] for series in rank_zero)
        windows = {
            "common_counter_coverage": (start, end),
            "under_pressure_20_to_40s": (max(20, start), min(40, end)),
            "both_long_requests_22_to_30s": (max(22, start), min(30, end)),
        }
        result = {
            name: {
                label: estimate_kv_imbalance(
                    run, a, b, args.full_attention_group, args.dp_size
                )
                for label, run in zip(args.labels, runs, strict=True)
            }
            for name, (a, b) in windows.items()
        }
        (args.out / "kv-imbalance.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
