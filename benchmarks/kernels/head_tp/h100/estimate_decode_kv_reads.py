# SPDX-License-Identifier: Apache-2.0
"""Estimate logical Full Attention KV bytes for a frozen single-token decode replay.

Each output token scans its full visible K/V context once per Full Attention
layer. The first output token sees the entire prompt. This matches the
Head-TP dummy-prefill replay's worker counters.
"""

import argparse
import csv
import json
from pathlib import Path

KV_DTYPE_BYTES = {"bf16": 2, "fp16": 2, "fp32": 4, "fp8": 1, "int8": 1}


def positive_int(value, field):
    if type(value) is not int or value < 1:
        raise ValueError(f"{field} must be a positive integer, got {value!r}")
    return value


def read_model(config_path):
    config = json.loads(config_path.read_text())
    config = config.get("text_config", config)
    layers = positive_int(config["num_hidden_layers"], "num_hidden_layers")
    types = config.get("layer_types")
    if types is None:
        if (
            config.get("use_sliding_window")
            or config.get("sliding_window")
            or (config.get("full_attention_interval", 1) > 1)
        ):
            raise ValueError("Mixed attention requires explicit supported layer_types")
        full_layers = layers
    else:
        if len(types) != layers or set(types) - {"full_attention", "linear_attention"}:
            raise ValueError(
                "Supported layer_types are full_attention and linear_attention"
            )
        full_layers = positive_int(
            types.count("full_attention"), "Full Attention layers"
        )
    if config.get("kv_lora_rank"):
        raise ValueError("This calculator models a per-head K/V cache, without MLA")
    q_heads = positive_int(config["num_attention_heads"], "num_attention_heads")
    heads = positive_int(
        config.get("num_key_value_heads", q_heads), "num_key_value_heads"
    )
    head_dim = config.get("head_dim")
    if head_dim is None:
        hidden = positive_int(config["hidden_size"], "hidden_size")
        head_dim, remainder = divmod(hidden, q_heads)
        if remainder:
            raise ValueError(
                "Specify head_dim when hidden_size is not divisible by Q heads"
            )
    head_dim = positive_int(head_dim, "head_dim")
    return full_layers, heads, head_dim


def request_work(path, bytes_per_context_token, long_min):
    text = path.read_text()
    requests = (
        json.loads(text)
        if text.lstrip().startswith("[")
        else [json.loads(line) for line in text.splitlines() if line.strip()]
    )
    if not requests:
        raise ValueError("The replay is empty")
    result = {}
    for request in requests:
        row = request["row"]
        if row in result:
            raise ValueError(f"Duplicate replay row {row}")
        prompt = positive_int(request["n"], f"row {row} input tokens")
        output = request["generated"]
        if type(output) is not int or output < 0:
            raise ValueError(f"row {row} output tokens must be a nonnegative integer")
        scans = prompt * output + output * (output - 1) // 2
        result[row] = {
            "row": row,
            "input_tokens": prompt,
            "output_tokens": output,
            "cohort": "long" if prompt >= long_min else "short",
            "context_tokens_scanned_per_full_layer": scans,
            "kv_read_bytes": scans * bytes_per_context_token,
        }
    return list(result.values())


def aggregate(rows):
    total_bytes = sum(row["kv_read_bytes"] for row in rows)
    return {
        "requests": len(rows),
        "input_tokens": sum(row["input_tokens"] for row in rows),
        "output_tokens": sum(row["output_tokens"] for row in rows),
        "context_tokens_scanned_per_full_layer": sum(
            row["context_tokens_scanned_per_full_layer"] for row in rows
        ),
        "kv_read_bytes": total_bytes,
        "kv_read_tb": total_bytes / 10**12,
        "kv_read_tib": total_bytes / 2**40,
    }


def reconcile(path, expected_head_tokens, expected_outputs):
    with path.open(newline="") as stream:
        steps = list(csv.DictReader(stream))
    if not steps:
        raise ValueError(f"No worker steps in {path}")
    ranks = sorted(
        key
        for key in steps[0]
        if key.startswith("rank") and key.endswith("_kv_head_tokens")
    )
    step_ids = {step["dp_call"] for step in steps}
    if not ranks or len(step_ids) != len(steps):
        raise ValueError(f"Missing rank counters or duplicate dispatches in {path}")
    head_tokens = sum(int(step[key]) for step in steps for key in ranks)
    tokens = sum(int(step["scheduled_decode_tokens"]) for step in steps)
    return {
        "path": str(path),
        "paired_steps": len(steps),
        "counted_kv_head_tokens_per_full_layer": head_tokens,
        "counted_scheduled_decode_tokens": tokens,
        "kv_head_token_difference": head_tokens - expected_head_tokens,
        "scheduled_token_difference": tokens - expected_outputs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "replay", type=Path, help="frozen plan JSON or formal replay JSONL"
    )
    parser.add_argument("--config", required=True, type=Path, help="model config.json")
    parser.add_argument("--kv-dtype", required=True, choices=KV_DTYPE_BYTES)
    parser.add_argument("--long-min", type=int, default=65536)
    parser.add_argument("--worker-csv", action="append", default=[], type=Path)
    parser.add_argument(
        "--per-request", type=Path, help="write per-request byte counts to CSV"
    )
    args = parser.parse_args()

    try:
        positive_int(args.long_min, "--long-min")
        layers, heads, head_dim = read_model(args.config)
        bytes_per_layer_token = 2 * heads * head_dim * KV_DTYPE_BYTES[args.kv_dtype]
        rows = request_work(args.replay, layers * bytes_per_layer_token, args.long_min)
        total = aggregate(rows)
        checks = [
            reconcile(
                path,
                total["context_tokens_scanned_per_full_layer"] * heads,
                total["output_tokens"],
            )
            for path in args.worker_csv
        ]
        if args.per_request:
            args.per_request.parent.mkdir(parents=True, exist_ok=True)
            with args.per_request.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    print(
        json.dumps(
            {
                "model": {
                    "full_attention_layers": layers,
                    "kv_heads": heads,
                    "head_dim": head_dim,
                    "kv_dtype": args.kv_dtype,
                    "kv_bytes_per_token_per_full_layer": bytes_per_layer_token,
                    "kv_bytes_per_token_all_full_layers": layers
                    * bytes_per_layer_token,
                },
                "total": total,
                "cohorts": {
                    name: aggregate([row for row in rows if row["cohort"] == name])
                    for name in ("short", "long")
                },
                "long_min_input_tokens": args.long_min,
                "worker_reconciliation": checks,
            },
            indent=2,
        )
    )
    if any(
        c["kv_head_token_difference"] or c["scheduled_token_difference"] for c in checks
    ):
        parser.exit(1, "Worker counters differ from the theoretical replay totals.\n")


if __name__ == "__main__":
    main()
