#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

usage() { printf '%s\n' 'Usage: run.sh {dp,head,tp,nano} {dummy,full} {perf,cpu,torch,torch-prefill} [start_row [count]]'; }
if [[ ${1:-} == --help ]]; then usage; exit 0; fi
if [[ $# -lt 3 || $# -gt 5 ]]; then usage >&2; exit 2; fi
mode=$1 phase=$2 kind=$3
if [[ ! $mode =~ ^(dp|head|tp|nano)$ || ! $phase =~ ^(dummy|full)$ || ! $kind =~ ^(perf|cpu|torch|torch-prefill)$ ]]; then
    usage >&2
    exit 2
fi
if [[ $kind == cpu && ( $phase != dummy || $mode != nano ) ]]; then
    printf '%s\n' 'cpu requires nano with dummy prefill.' >&2
    exit 2
fi
if [[ $kind == torch-prefill && ( $phase != full || $mode == nano ) ]]; then
    printf '%s\n' 'torch-prefill requires a vLLM mode with full prefill.' >&2
    exit 2
fi
h100_home=${HEADTP_HOME:-/opt/headtp}
model=${HEADTP_MODEL_DIR:-"$h100_home/model"}
work=${HEADTP_WORKDIR:-/workspace/headtp}
mkdir -p "$work"
cd "$work"
trace=${HEADTP_REPLAY:-"$PWD/issue05.csv.gz"}
start=${4:-10775}
count=${5:-15}
venv=vllm-env
if [[ $mode == nano ]]; then venv=nano-env; fi
model_type=$("$h100_home/$venv/bin/python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["model_type"])' "$model/config.json")
model_args=()
flash_attn_version=${HEADTP_FLASH_ATTN_VERSION:-3}
if [[ ! $flash_attn_version =~ ^[34]$ ]]; then
    echo 'HEADTP_FLASH_ATTN_VERSION must be 3 or 4.' >&2
    exit 2
fi
default_moe_backend=deep_gemm
if [[ $flash_attn_version == 4 ]]; then default_moe_backend=auto; fi
default_context=491520
export HEADTP_SERVED_NAME=qwen-2507
if [[ $model_type == qwen3_5_moe ]]; then
    if [[ $mode == nano || ( $phase == dummy && ${HEADTP_QWEN35_SYNTHETIC_HISTORY:-0} != 1 ) ]]; then
        echo 'Qwen3.5 dummy prefill requires the hybrid synthetic-history adapter.' >&2
        exit 2
    fi
    model_args+=(--language-model-only)
    default_context=262144
    HEADTP_SERVED_NAME=qwen35
fi
export MAX_CONTEXT=${MAX_CONTEXT:-$default_context} HF_HUB_OFFLINE=1 RAY_USAGE_STATS_ENABLED=0
test -s "$trace"
mkdir -p runs
output=$(mktemp -d "$PWD/runs/$mode-$phase-$kind-$start-XXXXXX")
printf 'Results in %s\n' "$output"
nvidia-smi topo -m > "$output/topology.txt"
grep -Eq 'NV[0-9]+' "$output/topology.txt"
"$h100_home/$venv/bin/python" -c 'import torch; assert torch.cuda.device_count()==2 and all(torch.cuda.can_device_access_peer(i,1-i) for i in range(2))'

if [[ $mode == nano ]]; then
    export CUDA_HOME=${HEADTP_NANO_CUDA_HOME:-/usr/local/cuda-12.9}
    export NANODEPLOY_GQA_ATTENTION_BACKEND=${NANODEPLOY_GQA_ATTENTION_BACKEND:-fa$flash_attn_version}
    export PATH="$h100_home/nano-env/bin:$CUDA_HOME/bin:$PATH"
    site=$(python -c 'import torch; from pathlib import Path; print(Path(torch.__file__).resolve().parent.parent)')
    export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$site/torch/lib:${LD_LIBRARY_PATH:-}"
    for pkg in "$site"/nvidia/*; do
        [[ ! -d "$pkg/lib" ]] || export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$pkg/lib"
    done
    if [[ $kind == torch ]]; then export HEADTP_NANO_TRACE_TRIGGER="$output/trace-start"; fi
    timeout -k 30 3600 python "$h100_home/bench/replay.py" "$mode" "$phase" "$kind" \
        "$trace" "$start" "$count" "$output" "$model" >"$output/engine.log" 2>&1
else
    export CUDA_HOME=${HEADTP_VLLM_CUDA_HOME:-/usr/local/cuda-13.0}
    export PATH="$h100_home/vllm-env/bin:$CUDA_HOME/bin:$PATH" PYTHONPATH="$h100_home/vllm"
    export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_KV_CACHE_LAYOUT=LBHNC VLLM_SKIP_P2P_CHECK=1
    export VLLM_ALLREDUCE_USE_FLASHINFER=0 VLLM_ALLREDUCE_USE_SYMM_MEM=0 OMP_NUM_THREADS=4
    args=("${model_args[@]}")
    if [[ -n ${HEADTP_MAX_NUM_SEQS:-} ]]; then
        args+=(--max-num-seqs "$HEADTP_MAX_NUM_SEQS")
    fi
    if [[ ${HEADTP_DP_NCCL:-0} == 1 && $mode != tp ]]; then
        args+=(--no-disable-nccl-for-dp-synchronization)
    fi
    dp_size=2
    tp_size=1
    if [[ $mode == tp ]]; then dp_size=1; tp_size=2; fi
    case ${HEADTP_ASYNC_SCHEDULING:-0} in
        0) args+=(--no-async-scheduling) ;;
        1) args+=(--async-scheduling) ;;
        *) echo 'HEADTP_ASYNC_SCHEDULING must be 0 or 1' >&2; exit 2 ;;
    esac
    if [[ $mode == head ]]; then
        default_head_config='{"head_tp":{"enabled":true,"admission":"load","tile":"work","max_splits":64}}'
        export HEADTP_ADDITIONAL_CONFIG="${HEADTP_ADDITIONAL_CONFIG:-$default_head_config}"
        args+=(--additional-config "$HEADTP_ADDITIONAL_CONFIG")
    fi
    if [[ $phase == dummy ]]; then
        if [[ $model_type == qwen3_5_moe ]]; then
            args+=(--kv-transfer-config '{"kv_connector":"DecodeBenchConnector","kv_role":"kv_both","kv_connector_extra_config":{"qwen35_synthetic_history":true}}')
        else
            args+=(--kv-transfer-config '{"kv_connector":"DecodeBenchConnector","kv_role":"kv_both","kv_connector_extra_config":{"startup_fill":true,"fill_mean":0.015,"fill_std":0.0}}')
        fi
    fi
    if [[ $kind != perf ]]; then
        mkdir -p "$output/trace"
        args+=(--api-server-count 1 --profiler-config
            "$(python -c 'import json,sys; print(json.dumps(dict(profiler="torch", torch_profiler_dir=sys.argv[1], ignore_frontend=True, torch_profiler_with_stack=False)))' "$output/trace")")
        export VLLM_HEAD_TP_PROFILE_DIR="$output/steps"
    fi
    setsid python -m vllm.entrypoints.cli.main serve "$model" \
        --host 127.0.0.1 --port 18567 --served-model-name "$HEADTP_SERVED_NAME" \
        --tensor-parallel-size "$tp_size" --data-parallel-size "$dp_size" --enable-expert-parallel \
        --seed 11 --load-format dummy --no-enable-prefix-caching \
        --max-model-len "$MAX_CONTEXT" \
        --max-num-batched-tokens "${HEADTP_MAX_NUM_BATCHED_TOKENS:-4096}" \
        --gpu-memory-utilization 0.87 --attention-backend FLASH_ATTN \
        --attention-config "{\"flash_attn_version\":$flash_attn_version}" \
        --block-size 256 --moe-backend "${HEADTP_MOE_BACKEND:-$default_moe_backend}" \
        --disable-custom-all-reduce --no-enable-flashinfer-autotune \
        --compilation-config "{\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"cudagraph_capture_sizes\":[${HEADTP_CUDAGRAPH_SIZES:-1,2,4,8}]}" \
        "${args[@]}" >"$output/engine.log" 2>&1 &
    pid=$!
    cleanup() {
        kill -TERM -- "-$pid" 2>/dev/null || true
        for _ in {1..15}; do
            kill -0 "$pid" 2>/dev/null || break
            sleep 1
        done
        kill -KILL -- "-$pid" 2>/dev/null || true
        wait "$pid" || true
    }
    trap cleanup EXIT
    ready=0
    for _ in {1..420}; do
        if curl -fsS --max-time 2 http://127.0.0.1:18567/health >/dev/null 2>&1; then
            ready=1
            break
        fi
        kill -0 "$pid" 2>/dev/null || break
        sleep 2
    done
    [[ $ready == 1 ]] || { tail -30 "$output/engine.log" >&2; exit 1; }
    timeout -k 5 3600 python "$h100_home/bench/replay.py" "$mode" "$phase" "$kind" \
        "$trace" "$start" "$count" "$output" "$model"
fi
