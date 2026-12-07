# SPDX-License-Identifier: Apache-2.0
"""Replay the same frozen Issue 5% rows through vLLM or NanoCP."""

import argparse
import cProfile
import csv
import gzip
import hashlib
import json
import os
import re
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from urllib.request import Request, urlopen

BASE_URL = "http://127.0.0.1:18567"
TRACE_SHA256 = "ffb1c265bfa69fdc554ca5bc9d4f3b53653920e142158349d642e6813960ca02"
ISSUE05_PROFILES = {
    "qwen3-1m-v1": (TRACE_SHA256, None),
    "qwen3-input-400000-v1": (
        "9cba3efbb900580a4e52dfa77f60ad603ce3bd2831a5a8763aaeee06bda653bb",
        400_000,
    ),
}
TRACE_STEPS = 16


@dataclass
class Row:
    index: int
    prompt: tuple[int, ...]
    budget: int
    arrival: float
    prompt_sha256: str

    def record(self):
        return {
            "row": self.index,
            "n": len(self.prompt),
            "generated": self.budget,
            "arrival_s": self.arrival,
            "prompt_sha256": self.prompt_sha256,
        }


def read_rows(path, start, count, max_context):
    profile = os.environ.get("HEADTP_REPLAY_PROFILE", "qwen3-1m-v1")
    if profile not in ISSUE05_PROFILES:
        raise ValueError(f"Unknown Issue 5% replay profile: {profile}")
    checksum, input_cap = ISSUE05_PROFILES[profile]
    if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
        raise ValueError(f"Expected the frozen {profile} Issue 5% CSV")
    with gzip.open(path, "rt") as stream:
        rows = [
            row
            for row in csv.DictReader(stream)
            if start <= int(row["row"]) < start + count
        ]
    if [int(row["row"]) for row in rows] != list(range(start, start + count)):
        raise ValueError("Incomplete slice of the frozen trace")
    origin = int(rows[0]["arrival_us"])
    requests = []
    for item in rows:
        index, length, budget = (
            int(item[key]) for key in ("row", "input_length", "output_length")
        )
        source_length = int(item["source_input"])
        expected = source_length if input_cap is None else min(source_length, input_cap)
        if length != expected or length + budget > max_context:
            raise ValueError(
                f"Row {index} violates {profile} or exceeds the engine context"
            )
        seed = f"headtp-qwen3-v1/20261122/{index}".encode()
        prompt = hashlib.shake_256(seed).digest(length * 2)
        requests.append(
            Row(
                index,
                struct.unpack(f"<{length}H", prompt),
                budget,
                (int(item["arrival_us"]) - origin) / 1e6,
                hashlib.sha256(prompt).hexdigest(),
            )
        )
    return requests


def post(endpoint, payload):
    return urlopen(
        Request(
            BASE_URL + endpoint,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        ),
        timeout=620,
    )


def warmed_rounds(rows, max_context, measured_label):
    # Separate seeds keep even a tiny measured request cold in the prefix cache.
    warmup = []
    for i, size in enumerate((64, 256)):
        length = min(size, max_context - 1)
        budget = min(4, max_context - length)
        prompt = hashlib.shake_256(f"headtp-warm-{i}".encode()).digest(2 * length)
        warmup.append(
            Row(
                -1 - i,
                struct.unpack(f"<{length}H", prompt),
                budget,
                0.0,
                hashlib.sha256(prompt).hexdigest(),
            )
        )
    return (("warm-short", warmup), (measured_label, rows))


def launch_vllm(args, rows, rep):
    target = max(rows, key=lambda row: len(row.prompt))
    profile_started = False

    def start_profile(delay):
        nonlocal profile_started
        with post(
            "/start_profile",
            dict(delay_iterations=delay, max_iterations=TRACE_STEPS),
        ):
            profile_started = True

    def run(row, body, epoch):
        time.sleep(max(0, epoch + row.arrival - time.perf_counter()))
        if row is target and rep == "torch-prefill":
            start_profile(delay=2)
        started = time.perf_counter()
        stamps, tokens, usage = [], [], None
        with post("/v1/completions", body) as stream:
            for line in stream:
                if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                    continue
                event = json.loads(line[6:])
                usage = event.get("usage") or usage
                for choice in event["choices"]:
                    chunk = (choice.get("logprobs") or {}).get("tokens", [])
                    if chunk and not stamps and row is target and rep == "torch":
                        start_profile(delay=16)
                    stamps.extend([time.perf_counter()] * len(chunk))
                    tokens.extend(chunk)
        if (
            not usage
            or len(tokens) != row.budget
            or usage["prompt_tokens"] != len(row.prompt)
            or usage["completion_tokens"] != row.budget
        ):
            raise ValueError(f"Invalid token usage on row {row.index}")
        return dict(
            row.record(),
            start=started,
            end=time.perf_counter(),
            first=stamps[0],
            last=stamps[-1],
            lateness_ms=(started - epoch - row.arrival) * 1000,
            output_sha256=hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
        )

    bodies = [
        dict(
            model=os.environ.get("HEADTP_SERVED_NAME", "qwen-2507"),
            prompt=row.prompt,
            temperature=0,
            max_tokens=row.budget,
            ignore_eos=True,
            stream=True,
            stream_options={"include_usage": True},
            logprobs=1,
            return_tokens_as_token_ids=True,
        )
        for row in rows
    ]
    try:
        epoch = time.perf_counter() + 0.25
        with (
            ThreadPoolExecutor(max_workers=len(rows)) as pool,
            (args.output / f"{rep}.jsonl").open("w", buffering=1) as log,
        ):
            jobs = [pool.submit(run, r, b, epoch) for r, b in zip(rows, bodies)]
            for job in jobs:
                print(json.dumps(job.result()), file=log)
    finally:
        if profile_started:
            with post("/stop_profile", {}):
                pass


def launch_nano(args, repetitions):
    from importlib.util import find_spec

    attention_backend = os.environ.get("NANODEPLOY_GQA_ATTENTION_BACKEND", "fa3")
    if attention_backend not in ("fa3", "fa4"):
        raise ValueError(
            f"Unknown NanoEngine GQA attention backend: {attention_backend}"
        )
    if (
        attention_backend == "fa4"
        and find_spec("nanodeploy.kernels.gqa_attention") is None
    ):
        raise RuntimeError("NanoEngine FA4 requires the nano-fa4-gqa.patch adapter")

    import ray
    from nanodeploy import LLM, SamplingParams
    from nanodeploy.engine.sequence import Sequence

    use_dlslime_rpc = args.nano_rpc == "dlslime"
    if use_dlslime_rpc:
        from dlslime import _slime_c

        if not _slime_c.available_nic():
            raise RuntimeError("DLSlime RPC requires an accessible RDMA interface")

    diagnostics = args.kind == "cpu"
    nano_config = dict(
        enforce_eager=False,
        cuda_graph_mode="full",
        mode="hybrid" if args.phase == "full" else "decode",
        dummy_prefill=args.phase == "dummy",
        dummy_weight=True,
        perfect_eplb=False,
        moe_routing_simulation_strategy="model",
        max_model_len=args.max_context,
        max_num_batched_tokens=args.max_context,
        gpu_memory_utilization=0.87,
        hierarchical_quantum_diagnostics=diagnostics,
        attention_dp=1,
        attention_sp=2,
        attention_tp=1,
        ffn_dp=1,
        ffn_ep=2,
        ffn_tp=1,
        max_num_recv_seqs=8,
        loop_count=args.nano_loop_count,
        routing_strategy="LeastBatch",
        scheduler_arch="legacy_global",
        segment_size=65536,
        kvcache_block_size=256,
        sp_backend="hao_basic",
        use_dlslime_rpc=use_dlslime_rpc,
        seed=11,
    )
    if max_num_seqs := os.environ.get("HEADTP_MAX_NUM_SEQS"):
        nano_config["max_num_seqs"] = int(max_num_seqs)
    (args.output / "nano-config.json").write_text(
        json.dumps(
            dict(
                nano_config,
                gqa_attention_backend=attention_backend,
                qwen_owner_prefill_adapter_installed=(
                    find_spec("nanodeploy.worker.gqa_prefill") is not None
                ),
                profiling_step=args.nano_trace_steps if args.kind == "torch" else 0,
            ),
            indent=2,
        )
        + "\n"
    )
    ray.init(
        address="local",
        _node_ip_address="127.0.0.1",
        num_gpus=2,
        num_cpus=12,
        include_dashboard=False,
        object_store_memory=512 * 1024**2,
    )
    engine = None
    profile = {}
    if args.kind == "torch":
        profile = dict(
            enable_profiler=True,
            profiler_mode="runtime_overhead",
            profiler_ranks=(0, 1),
            profiler_dir=str(args.output / "trace"),
            profiler_start_step=2**30,
            profiling_step=args.nano_trace_steps,
        )
    try:
        engine = LLM(
            str(args.model),
            master_address=f"{ray.util.get_node_ip_address()}:18584",
            ray_address="auto",
            **nano_config,
            **profile,
        )
        trigger = Path(os.environ["HEADTP_NANO_TRACE_TRIGGER"]) if profile else None
        for rep, rows in repetitions:
            cpu_profile = (
                cProfile.Profile(time.thread_time_ns, 1e-9) if rep == "cpu" else None
            )
            quantum_log = (
                (args.output / "cpu-quanta.jsonl").open("w", buffering=1)
                if cpu_profile is not None
                else nullcontext(None)
            )
            sequences = [
                Sequence(
                    list(row.prompt),
                    SamplingParams(
                        temperature=1e-6, max_tokens=row.budget, ignore_eos=True
                    ),
                )
                for row in rows
            ]
            target = max(sequences, key=lambda seq: len(seq.token_ids))
            records = {seq.seq_id: row.record() for seq, row in zip(sequences, rows)}
            refs = {seq.seq_id: seq for seq in sequences}
            pending = 0
            done = set()
            epoch, wall = time.perf_counter(), time.time()
            with (
                (args.output / f"{rep}.jsonl").open("w", buffering=1) as log,
                quantum_log as quanta,
            ):
                while pending < len(rows) or not engine.is_finished():
                    elapsed = time.perf_counter() - epoch
                    while pending < len(rows) and rows[pending].arrival <= elapsed:
                        seq = sequences[pending]
                        record = records[seq.seq_id]
                        record["start"] = epoch + rows[pending].arrival
                        record["lateness_ms"] = (
                            time.perf_counter() - record["start"]
                        ) * 1000
                        engine.add_request(seq)
                        pending += 1
                    if engine.is_finished():
                        if pending == len(rows):
                            break
                        time.sleep(min(0.002, max(0, rows[pending].arrival - elapsed)))
                        continue
                    if (
                        trigger
                        and rep == "torch"
                        and target.metric is not None
                        and target.metric.first_token_time is not None
                    ):
                        trigger.touch()
                        trigger = None
                    if cpu_profile is None:
                        outputs, *_ = engine.step()
                        if diagnostics:
                            engine.drain_quantum_diagnostics()
                    else:
                        active = (
                            target.seq_id not in done
                            and target.metric is not None
                            and target.metric.first_token_time is not None
                        )
                        began = time.perf_counter_ns()
                        cpu_began = time.thread_time_ns()
                        with cpu_profile:
                            outputs, *_ = engine.step()
                        cpu_ms = (time.thread_time_ns() - cpu_began) / 1e6
                        wall_ms = (time.perf_counter_ns() - began) / 1e6
                        for sample in engine.drain_quantum_diagnostics():
                            sample.update(
                                target_active=active,
                                driver_step_wall_ms=wall_ms,
                                driver_thread_cpu_ms=cpu_ms,
                            )
                            print(json.dumps(sample), file=quanta)
                    for seq_id, tokens in outputs:
                        record = records[seq_id]
                        metric = refs[seq_id].metric
                        if seq_id in done or len(tokens) != record["generated"]:
                            raise ValueError(
                                f"Invalid token usage on row {record['row']}"
                            )
                        done.add(seq_id)
                        record.update(
                            first=epoch + metric.first_token_time - wall,
                            last=epoch + metric.last_token_time - wall,
                            end=time.perf_counter(),
                            output_sha256=hashlib.sha256(
                                json.dumps(list(tokens)).encode()
                            ).hexdigest(),
                        )
                        print(json.dumps(record), file=log)
            if len(done) != len(rows):
                raise ValueError(f"Incomplete NanoCP replay in {rep}")
            if cpu_profile is not None:
                cpu_profile.dump_stats(str(args.output / "driver-cpu.pstats"))
    finally:
        try:
            if engine is not None:
                engine.exit()
        finally:
            ray.shutdown()


def verify_traces(directory, mode):
    if mode == "nano":
        rank_pattern = r"_rank_(\d+)\."
    else:
        axis = "tp" if mode == "tp" else "dp"
        rank_pattern = rf"(?:^|_){axis}(\d+)_"
    profiles = {}
    for path in sorted(directory.rglob("*.pt.trace.json*")):
        if not path.name.endswith((".pt.trace.json", ".pt.trace.json.gz")):
            continue
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt") as stream:
            events = json.load(stream)["traceEvents"]
        kernels = sum(event.get("cat") == "kernel" for event in events)
        rank = re.search(rank_pattern, path.name)
        if kernels and rank:
            profiles[path.name] = {
                "rank": int(rank[1]),
                "cuda_kernels": kernels,
                "graph_launches": sum(
                    "cudaGraphLaunch" in event.get("name", "") for event in events
                ),
            }
    if len(profiles) != 2 or {p["rank"] for p in profiles.values()} != {0, 1}:
        raise RuntimeError(
            f"Expected two worker traces with CUDA kernels, got {profiles}"
        )
    (directory / "trace-summary.json").write_text(json.dumps(profiles, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("dp", "head", "tp", "nano"))
    parser.add_argument("phase", choices=("dummy", "full"))
    parser.add_argument("kind", choices=("perf", "cpu", "torch", "torch-prefill"))
    parser.add_argument("trace", type=Path)
    parser.add_argument("start", type=int)
    parser.add_argument("count", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    if args.start < 0 or args.count < 1:
        parser.error("The row start must be non-negative and count must be positive")
    if args.kind == "torch-prefill" and (args.mode == "nano" or args.phase != "full"):
        parser.error("torch-prefill requires a vLLM mode with full prefill")
    if args.kind == "cpu" and (args.mode != "nano" or args.phase != "dummy"):
        parser.error("cpu requires nano with dummy prefill")
    args.max_context = int(os.environ.get("MAX_CONTEXT", "491520"))
    rows = read_rows(args.trace, args.start, args.count, args.max_context)
    if args.kind == "torch" and max(rows, key=lambda row: len(row.prompt)).budget < 64:
        parser.error(
            "Profiling requires a target request with at least 64 output tokens"
        )
    repetitions = warmed_rounds(
        rows, args.max_context, "1" if args.kind == "perf" else args.kind
    )
    if args.mode == "nano":
        args.nano_loop_count = int(os.environ.get("NANO_LOOP_COUNT", "16"))
        args.nano_rpc = os.environ.get("NANO_RPC_TRANSPORT", "ray")
        if args.nano_loop_count < 1 or args.nano_rpc not in ("ray", "dlslime"):
            parser.error("Invalid NANO_LOOP_COUNT or NANO_RPC_TRANSPORT")
        target = max(rows, key=lambda row: len(row.prompt))
        args.nano_trace_steps = max(
            0,
            min(64, target.budget - 32) // args.nano_loop_count * args.nano_loop_count,
        )
        if args.kind == "torch" and args.nano_trace_steps == 0:
            parser.error("Target output budget is too short for one profiled quantum")
    plan = [row.record() for row in rows]
    model_config = args.model / "config.json"
    settings = {
        "dp_size": 1 if args.mode in ("tp", "nano") else 2,
        "max_context": args.max_context,
        "model_config_sha256": (
            hashlib.sha256(model_config.read_bytes()).hexdigest()
            if model_config.is_file()
            else None
        ),
        "plan_sha256": hashlib.sha256(
            json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "row_start": args.start,
        "row_count": args.count,
        "output_budget": sum(row.budget for row in rows),
        "phase": args.phase,
        "mode": args.mode,
        "profile_kind": args.kind,
        "first_output": "ray_token_batch" if args.mode == "nano" else "http_token",
    }
    if args.mode == "nano":
        settings.update(
            sp_size=2, decode_steps=args.nano_loop_count, transport=args.nano_rpc
        )
    else:
        settings.update(
            async_schedule=os.environ.get("HEADTP_ASYNC_SCHEDULING"),
            max_num_seqs=os.environ.get("HEADTP_MAX_NUM_SEQS"),
            capture_sizes=os.environ.get("HEADTP_CUDAGRAPH_SIZES"),
            flash_attn_version=os.environ.get("HEADTP_FLASH_ATTN_VERSION"),
        )
        if args.mode == "head" and (
            config := os.environ.get("HEADTP_ADDITIONAL_CONFIG")
        ):
            head_tp = json.loads(config).get("head_tp", {})
            settings.update(
                packed_slots=head_tp.get("max_packed_requests", 1),
                routing=head_tp.get("routing", "joint"),
                decode_plan_window=head_tp.get("decode_plan_window", 1),
                decode_quantum_steps=head_tp.get("decode_quantum_steps", 1),
                decode_quantum_ms=head_tp.get("decode_quantum_ms", 50),
            )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "run-manifest.json").write_text(
        json.dumps({"version": 1, **settings}, indent=2) + "\n"
    )
    if args.mode == "nano":
        launch_nano(args, repetitions)
    else:
        for rep, batch in repetitions:
            launch_vllm(args, batch, rep)
    if args.kind in ("torch", "torch-prefill"):
        verify_traces(args.output / "trace", args.mode)


if __name__ == "__main__":
    main()
