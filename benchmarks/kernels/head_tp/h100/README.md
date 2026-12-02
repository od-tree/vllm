# Dual H100 Head-TP benchmark

The image builds the vLLM and NanoCP environments before the GPU is rented.
It includes pinned source revisions, the vLLM SM90a BF16/head-dim-128 FA3 build,
the NanoCP FA3 wheel and DLSlime extensions, both CUDA toolchains, and the Qwen
config and tokenizer. Runtimes use distinct Python environments and Torch
versions. NanoCP inherits the pinned CUDA 12.9 base stack. CUDA 13 vLLM uses
the wheel and dependencies recorded in the dual-H100 run. The image uses
YaRN 4× and the runner initializes dummy weights locally.

## Publish and rent

Build on a Linux amd64 builder with Docker Buildx. The registry reference below
is an example. Use a fresh tag for every release and a registry Vast can pull.

```bash
image=REGISTRY/TEAM/headtp-h100:v1
docker buildx build --platform linux/amd64 --tag "$image" --push \
    benchmarks/kernels/head_tp/h100
bash benchmarks/kernels/head_tp/rent_h100.sh --create-template "$image"
```

The template is private by default. For a private registry, configure registry
pull credentials in Vast. Use the resulting template hash for future rentals.

```bash
export VAST_H100_TEMPLATE_HASH=TEMPLATE_HASH
bash benchmarks/kernels/head_tp/rent_h100.sh OFFER_ID --bid_price 1.55
```

`VAST_H100_IMAGE` can also point directly to a published image digest. The benchmark
runtime runs no package install or source fetch. A cold host still needs to pull
the image. Reusing a stopped instance or a host with the exact layers cached
avoids a fresh pull. Check the offer's bandwidth charges before comparing
effective costs. Nsight is optional at image build time via
`--build-arg WITH_NSIGHT=1`.

## Replay and collect traces

Place `head_tp_eval/replays/qwen3-1m-v1/issue05.csv.gz` in
`/workspace/headtp/issue05.csv.gz` or set `HEADTP_REPLAY` to its path.

```bash
for mode in dp head nano; do
    bash /opt/headtp/bench/run.sh "$mode" dummy perf
    bash /opt/headtp/bench/run.sh "$mode" dummy torch
done
```

The default slice matches the November 29 benchmark with rows 10775–10789.
Pass a start row and count after the three required arguments to change it.
Each invocation writes to a fresh directory under `/workspace/headtp/runs`.
`HEADTP_ASYNC_SCHEDULING=1` selects native asynchronous scheduling for the
`dp` and `head` arms. For Head-TP use a vLLM checkout with the asynchronous
packed lease boundary in the container (set the image build argument
`VLLM_REF` to that revision). The original pinned revision retains a
single in-flight batch for Head-TP. Use `HEADTP_ASYNC_SCHEDULING=0` for the
synchronous controls.
`dummy perf` warms once and measures three rounds. `full perf` measures one
round after the server starts. The NanoCP author's hybrid GQA/CP2 route
hit a KV-slot mismatch for the 465K row in the previous run.

`torch` runs a separate diagnostic replay. Workers start a bounded CPU/CUDA
profile after the target request's first emitted token and a 16-step delay.
vLLM captures 16 steps. NanoCP warms once, then captures up to 64 steps
through its native worker profiler. Both engines keep CUDA Graph enabled. The runner checks
that there are two worker traces with GPU kernel events. Each diagnostic
directory includes Chrome trace files, which can be opened in Perfetto,
and a summary of kernel and graph-launch events. vLLM also records its
existing CUDA-event replay and gap measurements. If graph events are
unavailable on a hardware/runtime pair, use the CUDA-event records for
replay/gap timing and an Nsight run for graph-node attribution.

NanoCP defaults to the author's 16 decode iterations per scheduling quantum.
Set `NANO_LOOP_COUNT=1` to reproduce the earlier per-token scheduling probe.
The Qwen GQA implementation requires a 256-token KV block. Local servers
without RDMA use Ray for control traffic and keep DLSlime `hao_basic` for GPU
exchanges. Set `NANO_RPC_TRANSPORT=dlslime` on a server with an accessible
RDMA interface to opt into DLSlime RPC.

`run.sh nano dummy cpu` runs a separate CPU diagnostic pass after warmup.
`cpu-quanta.jsonl` records driver scheduling, Ray submit and wait, worker
timings, and token materialization. `driver-cpu.pstats` profiles the driver
thread's CPU time during `LLM.step()`. `nano-config.json` records the runtime
settings for each replay.

## Download breakdown of instance 63068307

These are package download figures from the job logs, converted to decimal GB.
They reconcile approximately with the observed transfer and do not come from
Vast invoice counters.

| Download | Approximate GB |
| --- | ---: |
| CUDA development libraries, Nsight, and NVRTC follow-up | 3.85 |
| Torch 2.14 + CUDA 13 wheels | 3.07 |
| NanoCP dependency resolution, including an accidental CUDA 13 Torch 2.15 stack | 3.68 |
| Native vLLM wheel, extra vLLM packages, and NanoCP FA3 wheel | 1.36 |
| Total from the package logs | 11.96 |

The NanoCP Torch 2.15 stack was removed and the build ultimately used the
base Torch 2.10 + CUDA 12.9 stack. Model configuration and tokenizer were
about 16 MB. No model weight files were downloaded. The locally archived
results, including traces, were about 9 MB compressed.

For a vLLM prefill window, run `run.sh dp full torch-prefill` or
`run.sh head full torch-prefill`. This arms the worker profiler just before
submitting the selected long prompt, with a two-step delay. The trace can also
contain work from other requests in that window.
