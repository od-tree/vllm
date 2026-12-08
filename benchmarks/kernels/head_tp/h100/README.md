<a id="dual-h100-head-tp-benchmark"></a>

# Dual H100 request-level TP benchmark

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
For Qwen3.5, point `HEADTP_MODEL_DIR` at the local FP8 config and tokenizer,
select a few rows that fit `MAX_CONTEXT`, and use `full perf` with `dp`,
`head` or `tp`. The `tp` mode is static TP2 with EP2. Replaying full prompts
materializes Gated DeltaNet state. All vLLM modes initialize random weights.
By default each engine chooses its own `max_num_seqs`. Set
`HEADTP_MAX_NUM_SEQS` to pass an explicit limit to vLLM or NanoCP.
To compare at a service-wide ceiling of eight requests, set
`HEADTP_MAX_NUM_SEQS=4` for DP2 and request-level TP and 8 for static TP2.
The per-engine token budget can be scaled the same way.

Each invocation writes to a fresh directory under `/workspace/headtp/runs`.
`HEADTP_ASYNC_SCHEDULING=1` selects native asynchronous scheduling for the
`dp` and `head` arms. For request-level TP use a vLLM checkout with the asynchronous
packed lease boundary in the container (set the image build argument
`VLLM_REF` to that revision). The original pinned revision retains a
single in-flight batch for request-level TP. Use `HEADTP_ASYNC_SCHEDULING=0` for the
synchronous controls.
`HEADTP_MAX_NUM_BATCHED_TOKENS` sets the per-engine vLLM step budget for
`dp` and `head` (default 4096). Set it to 8192 to compare larger prefill
chunks with the same request and packed-slot limits.
`dummy perf` and `full perf` issue two synthetic warmup requests (64 and 256
prompt tokens, up to four generated tokens each) on the same engine, then
replay the selected window once. Warmup and measured requests have separate
logs. The pinned NanoEngine GQA path previously
failed on a split prompt because master input rows exceeded local KV slots.
The Qwen adaptation applies `patches/nano-qwen-owner-prefill.patch` before
building NanoEngine (including its C++ block manager). For a real prefill
batch containing a split prompt, each master computes full causal GQA for
its own prompts. Per layer it installs K and V in the scheduler-assigned
decode pages; remote spans are transferred in bounded chunks on the SP group.
The span order follows the P/D migration code. Empty master lanes still
receive KV for shards they own. Split prompts use private pages because a
local block hash does not identify a shard's global causal prefix. This
co-located handoff is specific to the adaptation; label it in full-prefill
results. Dummy decode and the author's MLA implementation keep their paths.
The adapter does not distribute the quadratic prefill attention computation.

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

### Qwen3.5 synthetic-history preemption probe

Use a disposable copy of the Qwen3.5 runtime checkout. Run
`python benchmarks/kernels/head_tp/h100/synthetic-adapt.py --repo /path/to/checkout`
after applying the hybrid request-level TP changes. Launch the service with prefix
caching disabled and `DecodeBenchConnector` enabled. Use these
`kv_connector_extra_config` fields for the controlled test.

```json
{
  "qwen35_synthetic_history": true,
  "qwen35_synthetic_probe": true,
  "qwen35_force_preemption_probe": true
}
```

After a request loses its KV pages, the fixture restores the same synthetic
prefix of `num_prompt_tokens - 1` positions and the same initial GDN state.
V2 computes the last prompt token and replays the already-generated token IDs
at their original positions. Sampling resumes at the first new output
position. Request-level TP retires and reacquires the shared lease at a DP wave
boundary.

Run the probe against DP2, static TP2, and the local path of request-level TP.

```bash
python benchmarks/kernels/head_tp/h100/check_synthetic_preemption.py \
    --log /path/to/engine.log --block-size 1280 --owner 0
```

Set `--block-size` to the observed
attention page size. In the request-level TP service, set `min_context` above the probe's
prompt length to select the local path for the unforced request. Run the same
command with `--packed` to force TP2 for both probe streams. The probe checks
that the recovered stream matches the baseline, that one real preemption
occurred, and that both packed leases were refilled. Omit the two probe
flags for throughput measurements.

### Measuring decode plan reuse

Keep the replay plan, routing policy and packed slot limit fixed. Run the
`head` arm with the same `HEADTP_ADDITIONAL_CONFIG` and vary only
`head_tp.decode_plan_window` across 1, 2 and 4. Use a fresh result directory
for each arm. Compare TTFT, TPOT, token output gaps and the per-rank plan
counts printed at worker shutdown. Use `VLLM_HEAD_TP_PROFILE_DIR` in separate
diagnostic runs to measure graph gaps. Do not install the older planning
window wrapper when using the runner option.

`replay.py` writes `run-manifest.json` with the frozen plan fingerprint, output
budget, launcher settings and first-output definition. For incomplete replay
comparisons, give `analyze_request_replay.py` the authoritative `--plan` and
`--allow-incomplete`. Its pass fractions then use the full planned cohort as
the denominator. The occupancy plot accepts `--dp-size` for more than two
workers.

To benchmark the worker decode loop, set `HEADTP_ASYNC_SCHEDULING=1` and
compare `head_tp.decode_quantum_steps=1,2,4` at a fixed plan-window setting.
Start with a pair of real-prefill servers. Run the serving checker with
`--output-tokens 64` on both, save the step-1 reference, then compare the
quantum server using `--reference` and `--check-contention`. Verify that
the engine's shutdown log contains quanta longer than one step before
interpreting a performance comparison.

For the Qwen3.5 FA3 prefill regression with 1,280-token physical pages, run
`check_serving.py --model qwen35 --prompt-length 1279 --output-tokens 64
--head-counts 1 1 --compare-isolated --save reciprocal.json`. This pairs
the 1,279-token packed request on rank 0 with a 26-token packed request
on rank 1. Repeat with `--mixed-packed-prefill --save mixed.json` to keep
the short request local. Run both at plan window 1 and worker quantum 1
before enabling either optimization.

### Replaying on B300

Use the SM103 research build from the
[request-level TP feature guide](../../../../docs/features/head_tp_decode.md). Put
the SM103 vLLM environment at `HEADTP_HOME/vllm-env` and select
`HEADTP_FLASH_ATTN_VERSION=4`. `HEADTP_CUDAGRAPH_SIZES` accepts the comma-separated
capture sizes. `HEADTP_ADDITIONAL_CONFIG` can specify the request-level TP policy and
split cap for an ablation.

Use the same `HEADTP_MOE_BACKEND` across the vLLM comparison arms. The FA4
launcher defaults to `auto`, which lets vLLM resolve a backend for the model
and GPU. The H100 FA3 launcher keeps its `deep_gemm` default.

For Qwen3.5 dummy prefill, install the adapter in the disposable checkout and
set `HEADTP_QWEN35_SYNTHETIC_HISTORY=1`. Stage the 4× YaRN text configuration
in the model directory and set `MAX_CONTEXT=1010000` for the untruncated
workload. Run the small cross-page and forced-preemption checks first.

To reproduce the V2 DP synchronization setup used in the high-load Hopper
experiments, apply `patches/v2-dp-nccl.patch` to the DP2 and request-level TP checkouts
and set `HEADTP_DP_NCCL=1`. Apply `patches/disable-legacy-exchange.patch`
to the native DP2 comparison checkout. Record the physical page size,
kernel page size, replay coverage, and any fallback on each run.

For the NanoEngine Qwen3 GQA comparison, apply `patches/nano-fa4-gqa.patch`
after `nano-adapt.patch` and `nano-qwen-owner-prefill.patch`. Rebuild NanoEngine
and provision the SM103 DLSlime and DeepEP extensions in its own Python
environment. The B300 build uses Torch 2.10.0+cu129, CUDA 12.9.86 and
CuTeDSL 4.8.0 with FA4 source at `af5422c5c24e2f464d394295c5b2f659f9332217`.
Install FA4 in the NanoEngine environment.
`HEADTP_FLASH_ATTN_VERSION=4` selects FA4 for the replay launcher.
`NANODEPLOY_GQA_ATTENTION_BACKEND` can override the NanoEngine selection.
`HEADTP_NANO_CUDA_HOME` and `HEADTP_VLLM_CUDA_HOME` select the toolkits for their
respective environments. The NanoEngine patch preserves FP32 LSE for the
SP reduction and leaves the GQA cache and communication layouts intact.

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
