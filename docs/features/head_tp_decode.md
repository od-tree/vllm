<a id="request-level-head-tp-for-qwen3-moe"></a>

# Request-level TP for Qwen3 MoE

The V2 runner can split one request's GQA heads across a group of DP workers
from the first prefill chunk through decode. QKV projection, rotary embedding
and output projection stay on the owner. MoE follows the engine's EP layout.
Ordinary requests use full-head local KV. Mixed and chunked prefill run eagerly;
single-token decode supports full model graph replay.

## Run

For development benchmarks, stage only the pinned config and tokenizer, and
pass `--load-format dummy --seed 11` to both servers. Use the original layer
count, dimensions and FP8 configuration. For MoE comparisons, record the
routing strategy and apply it to every mode, for example
`VLLM_MOE_ROUTING_SIMULATION_STRATEGY=uniform_random`. Expert traffic depends
on routing even when the attention shapes are identical. Use the real
checkpoint and its learned router for final performance and quality validation.

### Fresh H100 rentals for the NanoCP comparison

Prefer resuming the prepared instance when the same two GPUs are available.
For a fresh rental, the [Vast launcher](../../benchmarks/kernels/head_tp/rent_h100.sh)
defaults to the public CUDA 12.9 / PyTorch 2.10 base pinned by NanoEngine's AE
Dockerfile. This supplies the base CUDA and EP libraries. Install the remaining
NanoCP components from the author's recipe, or set `VAST_H100_IMAGE` to a
registry reference for a prebuilt copy of the full AE image.

```bash
bash benchmarks/kernels/head_tp/rent_h100.sh --print-image
bash benchmarks/kernels/head_tp/rent_h100.sh OFFER_ID --bid_price PRICE
```

Verify NVLink and bidirectional CUDA P2P before starting the benchmark. The
current DP and request-level TP forks' validated wheel and native extensions use
PyTorch 2.14 / CUDA 13.0. For a three-way comparison, provision that runtime
separately on the retained disk and reuse it on subsequent runs. Check the
additional downloads before installing a fresh runtime. Development runs
initialize dummy weights on the rental instance.

### Attention builds and serving

Build the Hopper FA3 extension with `VLLM_HEAD_TP_FA3=1` in the build
environment. Alternatively point `VLLM_FLASH_ATTN_SRC_DIR` at the research
flash-attention checkout at `8e52178ea7471b6f368032882c018b1d7c9b18bc`
with `cmake/external_projects/patches/head_tp_step_metadata.patch` applied.
The vendor checkout at `57db5bb602f200b864acc600c3a50df4a50595c0` already
includes the same change. The research FetchContent build also applies the per-head page addressing patch. Rebuild the
FA3 extension when upgrading from the earlier per-layer split interface.
The operator needs the FA3 `row_split_counts` argument. On the 5090 development
machine the same distributed path uses FA2 with a single split.

```bash
VLLM_USE_V2_MODEL_RUNNER=1 VLLM_KV_CACHE_LAYOUT=LBHNC \
vllm serve /path/to/Qwen3-30B-A3B-Instruct-2507-FP8 \
  --tensor-parallel-size 1 --data-parallel-size 2 --enable-expert-parallel --async-scheduling \
  --attention-backend FLASH_ATTN --block-size 256 --max-model-len 4096 \
  --additional-config '{"head_tp":{"enabled":true,"max_context":4096,"admission":"load","tile":"work","max_splits":64}}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'
```

Use contiguous LBHNC BF16 KV, one full-attention KV group, and equal allocator
and kernel page sizes. The packed path accepts head dimensions 128 and 256, an even number
of KV heads, PP=1 and regular decode. Omit the head_tp configuration for the
native DPA baseline. For a bounded comparison, set the same graph capture sizes,
KV page size, EP options and request stream in both runs.

For the text backbone of `Qwen3.5-35B-A3B`, use `--language-model-only`,
internal DP routing with `admission=load`, and real prompt computation. A TP2
request assigns one KV head and eight query heads to each rank in the ten full
attention layers. The thirty Gated DeltaNet layers keep their recurrent state
on the request owner. Their block tables use the native allocator. The owner
applies the attention output gate after gathering the head outputs. The H100
research extension needs BF16 D256 kernels in addition to the Qwen3 D128
kernels. To check D256 against the FP32 attention reference, run
`torchrun --standalone --nproc-per-node=2 benchmarks/kernels/head_tp/check_distributed_decode.py --model-shape qwen3.5`.
Use the full-attention group's resolved block size when testing page
boundaries. The hybrid cache planner can increase the requested block size
to align attention pages with recurrent state. With two KV heads, a single
request can use TP2; a larger DP world can place other requests on other pairs.

### Blackwell B300 with FA4

Build the fork from source with `VLLM_HEAD_TP_FA4=1` on a CUDA 13
environment that targets SM103 or its CUDA architecture family. This selects
the pinned SwapAB FA4 source and applies the research patch. Use
`--attention-backend FLASH_ATTN --attention-config '{"flash_attn_version":4}'`
and `VLLM_KV_CACHE_LAYOUT=LBHNC` in the DP2, static TP2, and request-level TP runs.
Use the same FA4 build for all three. Check the resolved backend and runtime
kernel in each arm.

The V2 allocator and KV writers use physical LBHNC pages. SwapAB reads
128-token subtiles directly from those pages, including 1,280-token pages.
The packed table updates on the existing mapping invalidation boundary.
On SwapAB, the packed backend
stages an int32 split vector per rank and step. Each attention layer uses
that buffer directly. The split cap is bounded by the selected FA4 kernel.
The stock FA4 build's D256 path requires 128-token kernel pages. The
standalone packed operator can expand its per-head pages for that path.

Run the two-rank graph and causal chunk check against the actual allocator
page size. The example uses the 1,280-token Qwen3.5 page observed on Hopper.

```bash
torchrun --standalone --nproc-per-node=2 benchmarks/kernels/head_tp/check_distributed_decode.py \
  --model-shape qwen3.5 --block-size 1280 --fa-version 4
python benchmarks/kernels/head_tp/bench_head_pages.py \
  --case all --fa-version 4 --head-indexed --output /tmp/fa4-head-pages.json
```

The rank-3, head-indexed FA4 patch resolves physical single-head pages in
SwapAB decode and in the standard FA4 BF16 mainloop used for causal prefill.
The single-head page allocator remains a separate prototype. The serving
backend's packed cache continues to use its per-head row representation.

With internal DP routing and `admission=load`, V2 can queue the next batch
while the previous batch is in flight. Both ranks finish the submitted work
before confirming a packed lease change. The scheduler still considers new
requests and returns outputs each step. Use `--no-async-scheduling` for the
synchronous control. Other packed admission paths retain one in-flight batch.

For the two-rank example, with H KV heads and a B-token page, dense local KV occupies
`ceil(length / B)` pool blocks on the owner. A sharded request occupies
`ceil(length / (2*B))` blocks **on each participating GPU**. For local head
`h` and absolute position `t`, the physical page index is `t // (2*B)`,
the head slot within that page is `2*h + (t // B) % 2`, and the offset is
`t % B`. Each local head has 2B consecutive tokens. The scheduler accounts
for allocated pages on both workers, protects space for admitted requests'
growth, and returns pages to the regular pool on completion. Native logical
slot entries for packed requests refer to the null block. During decode the
writer routes those tokens to their packed pages. Mixed prefill masks their
native slot writes. Partial-head pages do not enter the prefix cache.

## Per-request TP widths on a multi-rank DP deployment

Use Qwen3 MoE with the V2 runner, internal DP routing, static model TP=PP=1
and `admission=load`. The attention width is chosen per request before its
first prefill chunk. For a DP4 deployment with four KV heads the deployment
arguments include:

```bash
--data-parallel-size 4 --tensor-parallel-size 1 --enable-expert-parallel \
--async-scheduling --additional-config '{"head_tp":{"enabled":true,"admission":"load","tp_sizes":[2,4]}}'
```

A completion or chat-completion request can require a particular width with
`"vllm_xargs":{"head_tp_size":4}`. Omit the argument to let the policy choose
local execution or a configured width. A required width waits for eligible
members and pages; an optional proposal can fall back to local execution.
The default widths are all divisors of the number of KV heads from two up to
the DP world size. The capacity check uses the narrowest configured width.

The engine chooses the owner and available helpers in a deterministic order
using the same load and free-page snapshot on all ranks. Head shards follow
that order, so neither contiguous GPU IDs nor owner rank zero are required.
For width W each member owns H/W KV heads and reserves
`ceil(token_budget / (W * block_size))` physical pages. Native requests still
use whole-head pages. The partition stays fixed until the request finishes or
is preempted. With the default single-lease executor on deployments larger than two ranks a rank may join one
packed lease at a time and continue serving ordinary local rows. DP4 can
run two disjoint TP2 leases or one TP4. DP6 can run TP4 and TP2 together.
The heuristic uses a width-dependent communication penalty; calibrate it
before comparing performance across topologies.

The general path exchanges Q/K/V and output packets on the existing DP
process group in a fixed collective order. Only the chosen members store KV
and compute the corresponding head slices. All DP ranks participate in each
packed layer's collectives, including idle workers. The two-rank deployment
retains its specialized packet kernels. Chunked prefill runs eagerly; uniform
decode reuses the same packed CUDA Graph across widths and member changes.

Run the distributed output and KV-byte check on four separate CUDA devices:

```bash
torchrun --standalone --nproc-per-node=4 benchmarks/kernels/head_tp/check_group_decode.py
```

The same fixture supports six ranks for concurrent TP2 and TP4. The
`--staged-gloo` diagnostic runs CUDA attention on the available devices with
host-staged Gloo transfers and eager execution. Use separate devices with
NCCL for graph or performance measurements.

The four-process CPU diagnostic `benchmarks/kernels/head_tp/check_group_leases.py`
checks queuing a required TP4 request while two TP2 leases are active, admitting
it after both pairs release their pages, and returning all pages to the pools.

### Multiple sharded requests in one batch

In internal `admission=load` mode, set `"max_packed_requests":2` inside
`head_tp` to allow a worker to own or help two resident requests at once.
The default of 1 retains the single-request execution paths. The limit
bounds leases on each participating rank, including the owner. An explicit
request waits when its group lacks a slot or enough KV pages. Each lease has
an owner-local slot and its own page budget, address table and lifetime.
The normal wave boundary drains submitted work before retirement or reuse.
Ordinary local requests may run alongside the sharded rows.

The batched executor separates the two decode layouts:

- **UniformBatchDecode** assigns each participating request a fixed stride
  of KV-head rows on a worker. A batch of equal-width TP2 requests uses
  contiguous `[request, local head]` rows.
- **VariableBatchDecode** computes the prefix sum of each request's actual
  local head count independently on every member. A batch with at least one
  unequal partition uses this executor, including its symmetric requests.

Both layouts consume a per-request position and query count piggybacked on
the DP shape handshake. Each decode layer gathers the owners' Q/K/V packets,
runs one paged FA call over the ordinary and packed rows, then gathers and
places O by owner batch row and global head. Both ranks use the same graph
class for a step, even when a helper has no local requests. With configured
unequal layouts the batched service captures separate fixed- and variable-stride
graphs. Capture space and padded communication grow with the configured limit.
Chunked prefill and mixed steps use an eager causal path. A service configured
for multiple slots uses the batched executor even when only one slot is active.

For example, start the existing server with
`--additional-config '{"head_tp":{"enabled":true,"admission":"load","max_packed_requests":2,"head_splits":[[1,3],[3,1]]}}'`.
Send concurrent requests with `vllm_xargs.head_tp_heads` set to `[2,2]` on
both, or to `[1,3]` and `[3,1]` respectively. Run
`torchrun --standalone --nproc-per-node=2 benchmarks/kernels/head_tp/check_batch_decode.py`
for numerical checks and
`torchrun --standalone --nproc-per-node=4 benchmarks/kernels/head_tp/check_group_leases.py --batched`
for the CPU Gloo slot reuse and waiting checks.

### Unequal KV head counts for TP2

For Qwen3 with four KV heads, opt in at startup with
`--additional-config '{"head_tp":{"enabled":true,"admission":"load","routing":"joint","tile":"work","head_splits":[[1,3],[3,1]]}}'`.
A completion or chat request can then require `"vllm_xargs":{"head_tp_heads":[1,3]}`.
The first count belongs to the owner; the remaining contiguous KV heads and
their associated query heads belong to the helper. The counts imply TP2.
If `head_tp_size` is also provided it must agree. Use `[2,2]` for a forced
equal control. Ordinary requests retain equal-group selection by default.
With `"auto_head_split":true` the placement policy can also consider the
configured unequal alternatives. The optional `asymmetric_extra_us` adds a
per-attention-layer execution cost to the unequal candidates (default zero);
it can be calibrated from matched graph measurements. A forced split still
honors its requested counts. Compare on the target workload before turning
on automatic selection.

The planner charges L × k/H tokens of work to the member assigned k of H
heads. Each member reserves `ceil(ceil(token_budget/block_size) * k / H)`
whole pages. Within complete page groups, consecutive token blocks of the
same head occupy adjacent slots; the final partial group uses its own compact
mapping. The layout stays fixed for the lease. Explicit head counts wait for
a feasible group. An unequal lease is exclusive among packed requests on its
members, which can still run ordinary local attention.

On two devices, the equal split retains the specialized packet kernels and
its captured graph. Enabling unequal layouts adds a packed graph for the
general executor, with a fixed number of padded head slots sized for the
largest configured shard. Switching between `1+3` and `3+1` reuses that graph.
The extra capture and buffer capacity cost memory. Run
`torchrun --standalone --nproc-per-node=2 benchmarks/kernels/head_tp/check_group_decode.py --unequal`
to compare the general executor with dense reference attention across a page
boundary and inspect the stored KV bytes. The serving checker accepts
`--head-counts 1 3` to validate the HTTP layout, conflicting widths and
greedy outputs against a saved local reference.

## Choose the parallel layout during prefill

The `head_tp.admission` option controls placement:

| Value | Decision |
| --- | --- |
| `longest` (two-rank default) | Use the existing longest-row rule or the custom policy's `select` method. |
| `local` | Keep optional requests local. This is the feature-on control for measuring host coordination overhead. |
| `load` (multi-rank default) | Score an arriving prompt for head splitting. Internal serving proposes collaboration in the frontend and confirms members and page reservations at the engines. |

Internal load admission defaults to `head_tp.routing="joint"`. At each new
request arrival the frontend chooses the owner and layout together, before
sending the request to an engine. It compares a local candidate, the configured
widths, and any enabled unequal layouts. The local candidate uses the first
rank that fits in native DP order. At a fixed uniform
width, the lightest feasible ranks form the group. For each unequal pair,
compare the enabled layouts on the first feasible owner in native DP order.
The score compares the largest rank demand after placement, plus the configured
width penalty. An explicit DP rank or existing streaming session keeps its
owner. Ordinary local work can run on a rank helping a packed lease.

If the frontend cannot execute any candidate immediately, an unpinned request
that can eventually fit locally waits at an owner with the smallest KV page
shortfall. A required split can wait at an owner with a compatible group.

Load reports separate ordinary requests from the owner's packed lease. A
request of projected context L contributes L/W to each of W members. This is
a forecast for decode (including the prompt of an admitted prefill). Free
pages and the declared output budget are used separately for capacity checks.
Each frontend provisionally charges its new requests until an owner report
includes the corresponding (client, ticket), or the request finishes. Reports
are revisioned per owner. At the existing wave boundary, the engines confirm
the proposed members and head counts if the required slots and pages are still
available. If concurrent arrivals changed feasibility, the engines can choose
different helpers while retaining the owner and respecting required widths.
The layout handshake runs at a DP wave boundary.

`head_tp.load_report_interval_ms` controls periodic load reports with unchanged
queue counts and defaults to 100 ms. Queue changes and committed layout
updates still report promptly. The admission cost defaults come from the
initial H100 BF16 estimates. Keep the same values for matched comparisons and
record explicit overrides when calibrating a different model or topology.

`routing="owner_first"` keeps the native owner policy and scores local
execution, the enabled widths, and any enabled unequal layouts for each new
request using actual shard demand. `"weighted_owner_first"` is an alias.
Use `"legacy_owner_first"` to reproduce the original owner-length heuristic.
With `"shadow"` the frontend logs the hypothetical joint placement and
dispatches through the original policy. Frontend page forecasts use the
attention page size reported by the engines, including on hybrid models.
`"route_reservations":false` disables the frontend's provisional demand
charges for ablation. Keep the scheduling, graph and FA settings matched.

### Reuse DP graph agreement across decode steps

Set `head_tp.decode_plan_window` to 2 or 4 with internal `admission="load"`
to try bounded graph plan reuse. The default is 1, which performs the full
agreement every step. This option requires a fixed DP world without fault
tolerance or LoRA. For ordinary and packed FULL single-token decode, a full
agreement can cover up to the configured number of dispatches. Each reuse
requires a unanimous CPU DP vote. Native attention can reuse a plan when the
local row counts change inside the agreed global bucket. Packed attention uses
one integer for the vote and requires stable dispatch shapes and advancing
routes. A layout update triggers a full agreement. The scheduler still admits
requests each step and publishes
individual tokens. Each worker logs native and packed reuse counts and
rejection reasons at shutdown. Use the same workload with window 1 to measure
the savings and the cost of unsuccessful votes.

### Run a bounded worker decode quantum

Enable `head_tp.decode_quantum_steps` with internal `admission="load"`,
the V2 runner, `--async-scheduling`, and one multiprocessing worker per
DP rank. This path requires `dp_sync_interval >= 2` and runs without
speculative decoding or fault tolerance. The default step budget is 1.
Try 2 or 4 first. `decode_quantum_ms` defaults to 50 and is checked after
each completed step. A single step may exceed that time.

Each worker stays in one execution loop for the quantum and returns one
result at a time. The engine consumes the result and publishes tokens
before granting another step. Idle helper ranks issue dummy forwards when
their peers execute real work. Engines vote at every step boundary.
EOS, observed aborts, preemption, batch transitions and pending client work
can stop the quantum early. The worker fences its device and acknowledges
closure before the engine can run the usual DP wave and lease updates.
Prefill and requests with a structured or resumable stream enter the
ordinary scheduler. The engine logs the observed quantum lengths at shutdown.

The native scheduler passes local prefills through and holds proposed or
capacity-mandated requests before allocating their first KV slots. The engine
piggybacks an admission/release flag on its existing global DP wave sync
(step one and every `dp_sync_interval` steps). On an event each rank supplies
offers up to its packed request limit and its current free page count.
All ranks confirm the same placements and incrementally charge each accepted
lease's demand and pages before checking the next offer. They reserve each
packed page budget before executing the first prompt chunk. Optional rejected offers
resume locally; capacity-mandated ones wait. This avoids a separate per-step
placement collective. A proposal arriving between sync points may wait for
the next one. Ordinary output streaming is supported; resumable input
sessions do not receive optional hints. External/hybrid, elastic and
engine-only deployments retain engine-side selection.

The engine-side fallback adds each running request's context length and the front waiting
request's length on each rank. For a candidate of length L, moving L/2 units
of work from its owner to its peer changes the maximum of the two rank loads.
The estimated saving per layer and per step is the reduction in that maximum
divided by `kv_tokens_per_us`, minus `split_overhead_us`. The policy scores
this over at most `horizon` remaining output tokens (bounded by the request's
remaining output budget). Changing layouts charges a copy of the remote KV heads
for each already-computed token at `migration_gbps`. A resident request can
keep its shards without paying the entry cost again. Each candidate also budgets
a prospective return at `return_fraction` of the estimated copy cost.

Initial values are 1400 full-head tokens/µs, 32 µs, 64 steps, 8 GB/s and
0 respectively. The first two approximate the H100 work64 full-layer data.
The bandwidth estimate uses an earlier warm one-layer migration (about 145 MB
in 18 ms). Zero prospective return assumes completion while packed. Decode-time
exit scoring is reserved for a future migration planner. Calibrate these
estimates for the deployment, particularly on the 5090 or with different tiles.
This models decode and KV movement; it does not predict prefill service time.
Chunked-prefill pinning and capacity-mandated splits take precedence in every
mode. Quantify the selector with matched native, local, longest and load runs.

When request-level TP is enabled, the V2 runner captures native and packed versions
of each uniform single-token FULL graph bucket. The existing DP padding
handshake carries the packed owner's starting KV position and scheduled token
count from the native scheduler output. A positive count from either owner
selects the packed path on both ranks (including a dummy helper) and supplies
the peer route for that step. The load and local admission policies exchange
candidate and lease capacity data together before native KV allocation.
With no votes the runner uses native attention and KV writes, skipping
request-level TP staging and its two per-layer exchanges. The enabled scheduler
still coordinates layouts on the host and the second graph uses extra capture
memory.

For a 4K-context functional smoke test use the same 3067-token request with
native DP, `admission=local`, and `admission=load`. For the load-policy run set
`kv_tokens_per_us=20` and `split_overhead_us=10` to exercise admission at
this length. Use the native run as the reference for `check_serving.py`.
These smoke-test coefficients are only for exercising the branch. For latency
comparisons match the backend, tile, scheduling setting, graph sizes and trace
across native DP and request-level TP. In the dual H100 harness set
`HEADTP_ASYNC_SCHEDULING=1` for the asynchronous pair or `0` for the
synchronous pair (the harness default).


`head_tp.policy_class` accepts the fully qualified Python class name of a
policy available on both workers. Its constructor receives the head_tp options.
It can subclass `DecodePolicy` in `vllm.v1.worker.gpu.head_tp_decode`.
In longest-row mode the DP engine invokes the custom selector at prefill
admission events before scheduling.
The load and local modes use their built-in joint selector. The FA3 worker chooses row splits
outside graph capture for each decode. Policy instances in the engine and
worker have separate state.

- `select(rows, *, peer_positions, rank, step)` receives local eligible
  `DecodeRow(req_id, position)` objects and the peer's batch history lengths.
  Only prefill candidates are eligible; a preempted packed owner must restore
  its original layout. The position used for admission includes the prompt. Return a local
  request ID or `None`. The default selects the longest eligible
  local request at or above `min_context`. This is a forced-collaboration
  policy for experiments.
- `splits(lengths, heads, *, block_n, sms, limit, rank, step)` receives local
  logical rows in batch order followed by one inbound slot. Return one integer
  in `[1, limit]` per entry. Return all ones to disable splitting for the step.
  Each value applies to the row's live KV heads. On Hopper the maximum split
  count is fixed at capture and the per-row values are device inputs to replay.
  Built-in choices for `tile` are `minimax`, `one` and experimental `work`.
  Load admission defaults to `work` with `max_splits=64`. For other modes,
  set both explicitly to reproduce the calibrated H100 profile.
  It sums local KV blocks across active heads, divides by 0.75 times the SM
  count, and splits each row just enough to meet that target chunk size,
  up to the captured bound. The legacy longest-row mode defaults to `minimax`.

A request can enter packed layout on its first prefill chunk. A selected
request stays packed throughout decode; a local decode stays local. On
preemption its KV can be discarded, but the original packed placement is
required before resuming. A request whose declared length bound exceeds
dense KV capacity must acquire a lease before it runs. The engine-side fallback votes on
whether prefill admission or lease maintenance is due. A steady decode step
bypasses the detailed snapshot and placement policy. Page growth, release,
the worker route handshake and FA tile selection continue to run as needed.
The earlier measurements below are retained for comparison.

### Proposed asynchronous migration during decode (design only)

A future policy can compute proposals off the decode critical path and review
them at a shared step interval (initial experiment: every 16 completed decode
steps). The proposal carries the request identity, layout version and KV
frontier. At an agreed boundary the ranks validate the version, request
liveness and capacity. A pending or stale proposal leaves the committed route
in force. No decode-time planner, timer or background copy runs in this version.

For a later dense-to-packed transition, the owner's existing LBHNC cache can
be viewed as `[4P, 256, 1, 256]` for the Qwen3 configuration. Map heads 0/1
directly to virtual slots `4*p+h` of each original dense page. Copy only
heads 2/3 to compact pages on the helper. This avoids a second owner-side
packed history; the original pages still occupy whole blocks. A 109,042-token
history then keeps 426 original pages on the owner instead of temporarily
adding 213 packed ones. A two-head allocation unit would also permit returning
the migrated half to the pool, at the cost of changing allocation and native
FA addressing.

During copying, pin the source and destination pages and keep decoding on the
old route. Copy sealed history, then dual-write or catch up tokens beyond the
copy frontier. Both ranks must agree on the activation step after the final
writes complete. Aborts, preemptions or layout version changes invalidate
pending proposals; recycle pages only after outstanding readers and copies
finish. Evaluate page-address stability, peak live pages, post-cutover token
equality and stalls separately from steady decode throughput.

### Decode Q/K/V staging

In single-token decode, the KV update hook writes ordinary rows into their
native slots and active owner heads into packed pages in one Triton launch.
The owner page address is valid even when its native slot is masked.
A second kernel writes the local FA query rows and the outgoing Q/K/V
packet directly from the post-RoPE Q/K and projection V, respecting their
row and head strides. After NCCL, one kernel fills the inbound FA query
rows and stores the peer's current K/V directly at the packed offset.
Inactive routes skip KV stores. Both query and send buffers have stable
addresses for graph replay. Mixed/chunked prefill keeps its own causal path.

On two RTX 5090s (FA2, one split), the balanced busy case compared this
change with the same output assembly at `ae2b3f4512`. Three independent
process pairs per version gave median slower-rank layer times of 4198.40 µs
before and 4162.56 µs after. In a separately instrumented graph the owner
interval from the first exchange return to attention entry fell from 34.02
to 3.30 µs. Hopper FA3/work64 needs a separate hardware measurement.

### Decode output placement

The Qwen3 attention layer reserves one extra token row in the output passed
to the attention op. FA writes local head groups into the visible prefix and
the outbound half-heads into the lower half of the spare row. After the NCCL
exchange, a single indexed write replaces the cooperating row's upper heads.
On a helper-only step it writes to the upper half of the spare row. The
output projection consumes only the visible prefix. The two-rank operator
benchmark uses the same padded allocation.

### Reusing the virtual decode page table

For uniform packed decode, the V2 worker keeps the expanded dense and packed
page IDs in the same graph-bound tensor across steps. It rebuilds on a bucket
change, request replacement or reorder, a local or peer logical page crossing,
a committed native block-table mutation, or a packed lease change. Mixed
prefill invalidates the saved mapping. An unversioned caller or a sliding
window table takes the conservative rebuild path. On hits the worker still
refreshes the active lengths, token offsets and return row before replay.
The `mapping_rebuild` profile stage is nested inside `mapping`; compare its
sample count to `stage` to distinguish rebuilds from reuse.

FA2 does not read the FA3 per-row split buffer. It skips planning and
uploading that vector while retaining the configured FA2 kernel dispatch.
FA3 continues to stage the per-row plan and scheduler metadata every step.

On dual RTX 5090 with the frozen `mixed4x2` workload, the owner measured
the following milliseconds per stable decode step. Each configuration used
one warmup and three measured rounds with the same tuned FA2 kernel dispatch.

| Metadata preparation | Stage | Page mapping | FULL replay | Replay gap | Step |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 0.376 | 0.244 | 15.573 | 3.125 | 18.698 |
| Skip FA2 row splits | 0.291 | 0.245 | 15.609 | 3.019 | 18.628 |
| Skip FA2 row splits and reuse mappings | 0.120 | 0.083 | 15.551 | 2.784 | 18.335 |

The owner rebuilt 12 times across 323 profiled steady steps. All greedy
output token hashes matched the native DP reference. These timings cover FA2;
Hopper FA3 timing requires a separate run.

### Sharing the FA3 decode schedule across layers

On each rank the runner stages lengths, page tables and requested row splits
before the model forward. One FA3 metadata build converts those requests to
effective splits in the backend's tile units. The runner copies the result into
fixed-address storage shared by all full-attention layers of that decode step.
Full graph buckets bind the matching slice during capture. Each forward uses
precomputed metadata and its own KV pointers and outputs. The FA3 combine
kernel resets the tile semaphore; for a single split FA3 clears the counter
after its main kernel. Reuse assumes sequential layers on the worker stream.
Mixed/chunked prefill uses its own causal launch shapes.

Run `python benchmarks/kernels/head_tp/check_fa3_step_metadata.py` on one
Hopper to exercise a rank's 48 FA3 layer calls, alternating 6 and 994 virtual
rows in two graph buckets. The test checks graph outputs against inline
preparation, effective counts, an empty row, semaphore reset and CUPTI launch
counts. The expected trace is one prepare per staged step, 48 main kernels
and 48 combines when the static split bound exceeds one.

## Verify

`torchrun --standalone --nproc-per-node=2 benchmarks/kernels/head_tp/check_distributed_decode.py`
captures one graph per process. Seven replays change request ownership,
cooperation, page offsets, input data and split counts, and check outputs
against FP32 attention.

For an end-to-end comparison, run
`python benchmarks/kernels/head_tp/check_serving.py --url http://localhost:8000 --model NAME --save baseline.json`
on the native server, then repeat on the enabled server with
`--save headtp.json --reference baseline.json`. This exercises two
concurrent requests, idle partners and a 256-token page crossing.

For a constrained-pool test use B=256, model length 4096 and
`--num-gpu-blocks-override 9` on the request-level TP server (eight usable blocks
per worker). Run the comparison with `--prompt-length 3067` against an
ordinary DPA reference with sufficient cache. Dense KV needs 12 blocks for
the prompt; packed KV needs six per GPU.

## Single-GPU FA3 layout experiment

Run `benchmarks/kernels/head_tp/bench_fa3_kv_layout.py` on one Hopper GPU
using the research FA3 extension described above. It benchmarks the attention
call for pure cooperative decode rows after the local shard is resident. Q
and BF16 KV are synthetic; the three cases share their underlying storage.
Each request has two local KV heads, eight Q heads per KV head and dimension
128. Pages are shuffled with a fixed seed; `--ordered-pages` selects a
contiguous physical allocation. Compare layouts within the same invocation.

| Layout | Rows per request | KV heads / tokens per FA page | Question |
| --- | ---: | --- | --- |
| virtual256 | 2 | 1 / 256 | Current per-head page-table addressing of the active shard |
| virtual512 | 2 | 1 / 512 | What changes when FA sees the full contiguous span of one head? |
| physical512 | 1 | 2 / 512 | What changes when both local heads share a row and one physical page table? |

The middle case allows the page-length effect and the row/head-grouping
effect to be measured separately. Per-head splits and their static bound
are identical across layouts at each sweep point. `--lengths` accepts a
ragged batch of cooperative requests; ordinary full-head background rows,
empty serving slots, KV update, NCCL and output splice are outside the timing
window. The page-table and Q views are built once before capture.

```bash
script=benchmarks/kernels/head_tp/bench_fa3_kv_layout.py
python "$script" --layout-check-only --lengths 1 255 256 257 511 512 513 8193
python "$script" --lengths 141698 --splits 1 8 32 64 128 > layout.jsonl
python "$script" --lengths 8193 141698 --splits 8 64 --ordered-pages > ordered.jsonl
```

The CPU check gathers every valid K/V token through each page table and
compares it bitwise to the chronological input. GPU runs also check every
graph output against independent FP32 attention. JSONL contains the shapes
and strides, complete uninstrumented graph GPU and host times in microseconds,
and kernel names, launch counts and stage timings from separate CUPTI replays.
Layout order rotates between timing rounds. `--profile-rounds 0` disables CUPTI.
Kernel names that do not match prepare, attention or combine remain visible
under other. Short cases can fit in L2; use the long case for bandwidth studies.

For DRAM traffic use Nsight Compute on separate runs. For example, run the
following command for each layout, changing `layout` and keeping the split,
length and seed fixed. The NVTX range contains one checked graph replay.

```bash
layout=virtual256
ncu --nvtx --nvtx-include "headtp_${layout}_s64/" --graph-profiling node \
  --metrics dram__bytes_read.sum,dram__bytes_write.sum --csv \
  --log-file "${layout}-s64.csv" \
  python "$script" --lengths 141698 --splits 64 --layouts "$layout" --ncu
```

Use the main kernel's counters and duration when investigating KV loads;
the complete graph also contains scheduler preparation and, for split
attention, reduction. Scaling with page length or grouped heads indicates
sensitivity to that representation. Timing alone cannot establish a TMA
transition or a pipeline stall. The fork's single-query decode TMA guard
still sees an effective query height of eight in all three cases. Inspect
the selected kernel and SASS/counters before attributing a difference to TMA.

## Calibrating the split planner and observing Hopper instructions

Use `benchmarks/kernels/head_tp/bench_fa3_splits.py --suite work --repeat 0`
on a single Hopper GPU. Run with repeat IDs 0, 1, 2 in separate processes.
Each shape specifies counts and lengths of two-KV-head foreground shards
and full four-head background requests. The virtual page table preserves
the two physical layouts. All candidates for a shape see the same Q/K/V
and are checked against FP32. The measured interval contains FA3 metadata,
forward and combine in a graph. Worker staging, empty serving slots, KV
writes and inter-rank communication are outside this experiment. The JSONL
records include the static bound, per-row requests, alias names for identical
plans and the uninstrumented replay samples. Use `--suite confirm` for the
additional evaluation shapes. `--block-n` describes the experimental binary's
compiled BlockN; it does not change kernel dispatch.

The H100 calibration used 11 training shapes to select a target chunk size
from seven wave factors and five minimum chunk lengths at fixed cap 64. For
`tile=work`, let b[i] be the row's KV length rounded up to blocks and h[i]
its local KV head count. The target is ceil(sum(b[i]*h[i]) /
round(0.75*SMs)), at least one block. Request ceil(b[i]/target) splits per
row, clamped to [1, max_splits]. The kernel may coalesce empty tail splits.
The same graph can change counts on replay. Calibrate separately for a
different device, physical tile or head size.

`trace_fa3_decode.py` invokes one marked eager FA3 operation using the same
packed BF16 bytes and verifies its output. This separates intrusive SASS
instrumentation from timing. For CUDA 13.0 on H100, the following worked with
the official NVBit v1.8.2 x86_64 release:

```bash
cmake -S "$NVBIT/tools/opcode_hist" -B /tmp/opcode-hist -DNVBIT_TOOL_CUDA_ARCHITECTURES=90a
cmake --build /tmp/opcode-hist -j 3
LD_PRELOAD=/tmp/opcode-hist/opcode_hist.so COUNT_WARP_LEVEL=1 EXCLUDE_PRED_OFF=1 \
  python benchmarks/kernels/head_tp/trace_fa3_decode.py --split 64
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node \
  -o layout-graph python benchmarks/kernels/head_tp/bench_fa3_kv_layout.py \
  --lengths 141698 --splits 64 --layouts virtual256 --ncu
```

For per-PC counts, the research tool keys selected main-kernel instructions
by the function-relative offset from NVBit's `Instr::getOffset()` and opcode.
Match these offsets with `cuobjdump --dump-sass --function MANGLED_SYMBOL LIB`
on the exact loaded library. Nsight Systems' CUDA kernel table identifies the
symbol and graph node. Dynamic warp instruction counts and static PCs describe
execution, not stall cycles, achieved bandwidth or DRAM transactions.

For the layout and split microbenchmarks, pass `--prepare-per-step` to time
layer replay using a prebuilt schedule. The default includes inline preparation
to reproduce the earlier sweeps. Charge the one metadata build and buffer copy
separately when estimating complete step latency.

## Two-Hopper single-layer comparison

Run one process per GPU on the same NVLink-connected Hopper pair. Use this
fork's cache ops and patched FA3 extension. For NanoCP, install the FA3 wheel
specified in NanoEngine's AE Dockerfile and its native DLSlime `hao_basic`
backend. Use the NanoEngine checkout at
`8abce29fe3ba0af3cd785b5e533b5b4b22ae70d5`. Each command starts fresh
processes so the upstream communication buffers belong to one graph shape.

```bash
script=benchmarks/kernels/head_tp/bench_two_rank_attention.py
out=local_research/test-results/compat/kernels/two-rank
for load in smoke idle light busy; do
  for method in dp nanocp headtp; do
    torchrun --standalone --nproc-per-node=2 "$script" \
      --method "$method" --case "$load" --nano-root ../NanoEngine \
      --output "$out/$load-$method.json" || exit 1
  done
done
```

All methods use the same BF16 Q/K/V, request owners, page size 256, and
32 Q / 4 KV heads of dimension 128. Compare `input_sha256` (logical inputs),
`placement` and `lengths` (rank ownership) across runs. Each rank reads
two KV heads of the shared request. Place the full-head background requests
in descending length order on the side with fewer background tokens, giving
the helper the first request on a tie. DP and NanoCP use the same initial
owners as request-level TP.

| Case | Original rank 0 batch | Original rank 1 batch |
|---|---|---|
| smoke | 513 + 17 | 129 |
| idle | 141,698 | empty |
| light | 141,698 + 2 × 512 | 2 × 512 |
| busy | 141,698 + 4 × 16,384 | 4 × 16,384 |

In busy, each rank reads 545,540 KV head-tokens after head sharding
(2 × 141,698 + 4 × 4 × 16,384). Earlier light and busy results placed all
background requests on rank 1. With the same seed and RNG environment,
the logical-input hashes are preserved across the placement change.

DP keeps each owner's original batch and uses native FA3 auto. NanoCP runs
the upstream GQA operator with its published FA3 and Q/O/LSE IPC exchanges,
splitting the long prefix at a page boundary. It uses separate NHD caches.
Request-level TP uses the serving worker with packed LBHNC pages, `tile=work`, and
`max_splits=64`. DP and NanoCP write ordinary rows with vLLM's KV write
kernel. Request-level TP uses the serving worker's combined ordinary/packed KV writer.

The GPU interval starts after a common NCCL start fence and includes the
current token KV write, attention, required exchanges, output assembly and
rank combine. The JSON reports the median of the paired per-sample maximum
GPU times over both ranks. It also retains individual rank samples, host
replay-and-sync latency including the fence, and per-stage CUDA events on
a separate instrumented graph. Each layer consumes precomputed DP/request-level TP
step metadata. Initial prefix placement, CPU step staging, projections and
MoE are outside this interval. FP32 output checks cover every owner's rows
before timing. A second replay changes Q and makes the newest KV token
dominant for one Q head per KV group, including across the rank boundary.

<a id="rank-local-dp-and-head-tp-attention-on-one-hopper"></a>

### Rank-local DP and request-level TP attention on one Hopper

```bash
python benchmarks/kernels/head_tp/bench_single_rank_batch.py --case all \
  --output local_research/test-results/compat/kernels/single-rank-batch.json
```

This compute-only comparison uses the two-rank benchmark's cases, seed and
input hash. For native DP, each rank runs full-head FA3 on its own original
requests. In the busy case both ranks run four 16,384-token requests, and the owner
also runs the entire 141,698-token request. An idle DP helper
has zero compute time and no graph samples. The request-level TP owner and helper
replay their production FA3 calls with packed KV, ordinary local requests
and inactive virtual rows. The same GPU runs all active graphs in rotating
order. Each graph uses prepared step metadata. Both local DP outputs and the
reassembled request-level TP output are checked against unpaged FP32 GQA.

The JSON records per-path GPU and host samples, separate CUPTI kernel and
stage times, and per-shard split counts. In each round, take the larger
local GPU time independently for DP and request-level TP. Their medians are
`estimated_dp_us` and `estimated_sharded_us`. The median paired difference
`dp_minus_sharded_us` estimates the compute time saved by splitting heads.
Q routing, KV writes, NCCL and output assembly are outside the timed region.
Earlier files containing `full_minus_sharded_us` used a consolidated batch.

## Profile a serving step

Set `VLLM_HEAD_TP_PROFILE_DIR` in the server environment to a fresh directory
per run. Both the native DP baseline and the V2 packed worker use this switch.
The engine and worker processes write separate `steps-<pid>.jsonl` files with
DP rank, monotonic start time and elapsed milliseconds. The profile is off by
default. Use a local filesystem and run the client on the same machine for
comparison by timestamp.

For the two-rank mixed workload, start the desired server configuration and run:

```bash
python benchmarks/kernels/head_tp/bench_serving_batch.py \
  --case mixed4x2 --trace head_tp_eval/replays/qwen3-original-v1/issue05.csv.gz \
  > client.jsonl
python benchmarks/kernels/head_tp/summarize_step_profile.py \
  "$VLLM_HEAD_TP_PROFILE_DIR" client.jsonl --case mixed4x2 --packed
```

Omit `--packed` for native DP or local-only admission. The summary selects the
longest overlapping stable window on both ranks within each measured round,
checks actual row counts, context lengths and layout, and trims boundary steps.
`wall_ms` measures replay start to replay start. CUDA events measure FULL model
replay and the gap before the next replay on the worker stream. Events are read
after completion without synchronizing each decode step. The gap can include
other GPU work and waiting for the next submission. CPU measurements cover
scheduling, admission, snapshot serialization and Gloo collectives, graph
dispatch, input and block-table preparation, and packed route staging.
Parent stages include their children, and both ranks may wait in the same
collective. Compare per-rank durations and retain unprofiled runs for absolute
performance claims.

For a request-level TP run, set
`VLLM_HEAD_TP_KV_PROFILE_DIR` to a fresh local directory for each arm. Uniform
single-token FULL decode records local and sharded KV head-token counts from
CPU batch metadata and existing packed spans. Dummy helpers contribute their
actual shard work. The worker buffers its records and flushes them on a clean
server shutdown. Completion markers include the DP world size and number of
records, including zero-sample workers. The diagnostic adds no new collective
or GPU readback.
The count excludes padded rows and the masked dense copies of packed requests.
It measures logical KV demand before tiling, rather than measured HBM traffic.

```bash
python benchmarks/kernels/head_tp/h100/summarize_kv_work.py \
  "$VLLM_HEAD_TP_KV_PROFILE_DIR" --requests formal.jsonl --out kv-summary
```

Optional `--graph-profile "$VLLM_HEAD_TP_PROFILE_DIR"` joins CUDA event timings
when that profiler was enabled in the same run. Run the replay client on the
same host. With both profilers enabled, the step summary uses the dispatch
sequence to exclude replay gaps that span a missing dispatch, including on an
idle helper.

On dual RTX 5090, the Qwen3-30B-A3B-Instruct-2507-FP8 random-weight
`mixed4x2` run used a 109,042-token prompt plus three short requests on the
owner and four short requests on the helper. The 5090 test checkout used
the experimentally tuned FA2 dispatch (32 native splits, 64 packed splits).
The table gives owner milliseconds per step, averaging the three round means.
Each round covered 107–109 steady intervals; all input and output hashes
matched. One local-only round timed out and was repeated after restarting.

| Mode | FULL replay | Replay gap | Wall |
| --- | ---: | ---: | ---: |
| Native DP | 17.37 | 2.80 | 20.17 |
| Local admission | 17.32 | 4.02 | 21.34 |
| Load admission | 15.56 | 4.49 | 20.05 |

Load admission spent 1.34 ms in the engine coordinator, including 1.25 ms in
the snapshot exchange and 0.038 ms choosing the lease. The size and payload
collectives took 0.41 and 0.50 ms including peer wait. The worker spent
0.38 ms staging packed metadata, including 0.24 ms on route and page mapping.
The 1.82 ms replay saving largely offset the 1.69 ms additional gap. The
three native and load wall-time ranges overlapped.

### Fixed decode placement on two RTX 5090s

On the same frozen `mixed4x2` requests and FA2 configuration, both request-level TP
versions packed the long request at position zero in every round. The following
owner timings are means of three round means after one warmup, using the
overlapping four-request decode batches on each rank (107–109 intervals per
round). The three modes were run sequentially on the same machine. All
per-request input and output token hashes matched native DP.

| Mode | FULL replay (ms) | Replay gap (ms) | Step (ms) |
| --- | ---: | ---: | ---: |
| Native DP | 17.32 | 2.54 | 19.86 |
| Request-level TP with per-step reselection | 15.55 | 4.25 | 19.81 |
| Request-level TP with fixed decode placement | 15.54 | 3.81 | 19.35 |

The fixed-layout path took zero full admission snapshots in all three steady
windows; the previous path took 107, 107 and 109. Engine coordination averaged
0.53 ms versus 1.28 ms previously. The two-rank event vote and KV growth and
release coordination are still active.

With the frontend proposal and wave-sync confirmation path, a follow-up run
of the same workload measured 15.60 ms FULL replay, 3.16 ms replay gap and
18.76 ms wall per step on the owner. The paired native DP run measured 17.33,
2.68 and 20.01 ms respectively. Each mode ran one warmup and three measured
rounds. There were zero lease confirmations during all three stable mixed
decode windows. The pinned test and a separate run using automatic owner
routing both packed at position zero and matched the reference output token
hashes. Automatic routing was a correctness check; the timings use fixed owners.

### Rank-local single-head KV page prototype

The prototype uses one allocator page per KV head per 256-token block.
At BF16 and head dimension 128 this occupies 128 KiB per attention layer
(K and V together). Group zero is padding. An aligned allocation of four
consecutive pages has exactly the LBHNC bytes of a native full-head block.
On fragmentation, the allocator can satisfy the same request from individually
free pages. Its request table retains the global head number and chronological
block order. Releasing selected heads leaves the surviving physical IDs intact.
The caller must wait for outstanding reads and copies before releasing pages.

The isolated single-layer entry point is
`benchmarks/kernels/head_tp/bench_head_pages.py`. It compares the native
full-page layout, aligned head pages, and fragmented head pages at equal total
pool capacity using the same input digest. Fragmentation is produced by
releasing half the heads of a live allocation. The aligned path uses the native
GQA block table and cache writer. If any request has scattered pages, one
varlen FA call handles the batch using one row per request/head. Chunked and
mixed queries are reordered by head, then returned to token-major order.
The worker constructs slots and page tables before graph capture.

Pass `--head-indexed` to also run aligned and fragmented caches with the
head-indexed Hopper FA3 path. Its page table is [request, logical KV head,
logical block], and its physical K/V each have one head per page. FA3 uses
the logical KV head count for GQA and scheduler dispatch. The CTA selects
the table slice for that head and loads physical head zero at the resulting
page ID. Q/O and query lengths stay in request/token order in both TMA and
non-TMA paths. The existing two-dimensional table uses its native addressing.
This prototype targets SM90 BF16/d128 forward with separate KV writes. To
select it from Python, pass `layout="head_indexed"` to `HeadPageBatch.from_pool`.

Build with `VLLM_HEAD_TP_FA3=1` (the pinned revision includes step metadata
and FetchContent applies the addressing patch), or apply `cmake/external_projects/patches/head_tp_per_head_pages.patch`
to the metadata-enabled FA3 source at `57db5bb` and rebuild the extension.

H100 comparison:

```bash
python benchmarks/kernels/head_tp/bench_head_pages.py --device cuda:0 \
  --case all --head-indexed --decode-length 109102 \
  --output local_research/test-results/compat/kernels/single-head-pages/h100.json
```

The benchmark checks current writes and chronological attention against FP32.
CUDA timing uses separate graphs for KV writes, attention (including query
reordering if needed), and the combined operation. Timings exclude projection,
scheduling and batch metadata construction; setup time is reported separately.
CPU mode provides a paged reference execution for address validation. This
prototype has exclusive request ownership; the serving allocator, prefix cache,
cross-rank migration and asynchronous retirement remain separate integration work.

With the rebuilt Hopper BF16/d128 extension, GPU 0 measured the following
single-layer write-plus-attention CUDA Graph times in microseconds (median
of three separate runs, 31 replays per timing sample). The second H100 ran
one replication. The decode and mixed cases include a 109,102-token row.

| Layout and addressing | Prefill | Decode | Mixed |
| --- | ---: | ---: | ---: |
| Native full pages | 28.28 | 92.65 | 266.56 |
| Aligned head pages, native view | 28.19 | 93.03 | 271.07 |
| Fragmented, expanded FA rows | 43.76 | 92.60 | 205.06 |
| Aligned, head-indexed FA3 | 27.98 | 93.01 | 269.06 |
| Fragmented, head-indexed FA3 | 28.04 | 92.64 | 266.89 |

A separate trace matched the forward kernel names and grid/block dimensions
of the indexed layouts to native in each case. All layouts passed FP32
attention checks, exact KV checks, and modified-input graph replays. Indexed
addressing removes the prefill reordering penalty for the tested fragmentation
pattern. The expanded-row control remains faster for this specific mixed
batch. These timings exclude serving and table construction.
