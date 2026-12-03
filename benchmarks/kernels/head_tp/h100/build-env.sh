#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "${HEADTP_HOME:-/opt/headtp}"
vllm_ref=$1
fa_ref=$2
export MAX_JOBS=$3 CMAKE_BUILD_PARALLEL_LEVEL=$3 TORCH_CUDA_ARCH_LIST=9.0
with_nsight=$4

packages=(
    libnuma-dev libibverbs-dev ibverbs-providers
    cuda-nvcc-13-0 cuda-cudart-dev-13-0 cuda-nvrtc-dev-13-0
    libcublas-dev-13-0 libcurand-dev-13-0 libcusolver-dev-13-0
    libcusparse-dev-13-0 libnvjitlink-dev-13-0
    libcublas-dev-12-9 libcurand-dev-12-9 libcusolver-dev-12-9 libcusparse-dev-12-9
)
if [[ $with_nsight == 1 ]]; then packages+=(cuda-nsight-systems-13-0); fi
DEBIAN_FRONTEND=noninteractive apt-get update
DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends "${packages[@]}"
rm -rf /var/lib/apt/lists/*

fetch() {
    local dest=$1 repo=$2 ref=$3
    git init -q "$dest"
    git -C "$dest" remote add origin "https://github.com/$repo.git"
    git -C "$dest" fetch --depth=1 origin "$ref"
    git -C "$dest" checkout --quiet --detach FETCH_HEAD
    [[ $(git -C "$dest" rev-parse HEAD) == "$ref" ]]
}
fetch vllm od-tree/vllm "$vllm_ref"
fetch fa3 od-tree/flash-attention "$fa_ref"
fetch nano nano-infra/NanoEngine 8abce29fe3ba0af3cd785b5e533b5b4b22ae70d5
fetch slime nano-infra/DLSlime 4f1fce6a45e3310cbc80f474f0264e4fa88b1f5e
dummy_patch="$PWD/bench/patches/dummy-compat.patch"
if git -C vllm apply --check "$dummy_patch" 2>/dev/null; then
    git -C vllm apply "$dummy_patch"
else
    # Multi-request KV management looks up the capacity of the request's slot.
    git -C vllm apply --exclude=vllm/v1/core/kv_cache_manager.py "$dummy_patch"
    git -C vllm apply "$PWD/bench/patches/dummy-batched-kv.patch"
fi
git -C nano apply --ignore-space-change "$PWD/bench/patches/nano-adapt.patch"
git -C nano apply --ignore-space-change "$PWD/bench/patches/nano-qwen-owner-prefill.patch"
head_pages_patch="$PWD/vllm/cmake/external_projects/patches/head_tp_per_head_pages.patch"
if [[ -f "$head_pages_patch" ]] && ! git -C fa3 apply --reverse --check "$head_pages_patch" 2>/dev/null; then
    git -C fa3 apply "$head_pages_patch"
fi
git -C fa3 submodule update --init --depth 1 csrc/cutlass

# Preserve the original image's Torch 2.10/CUDA 12.9 stack for NanoCP.
uv venv --system-site-packages --python "$(command -v python3)" nano-env
export PATH="$PWD/nano-env/bin:/usr/local/cuda-12.9/bin:$PATH"
export CUDA_HOME=/usr/local/cuda-12.9
site=$(nano-env/bin/python -c 'import torch; from pathlib import Path; assert torch.__version__=="2.10.0+cu129"; print(Path(torch.__file__).resolve().parent.parent)')
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$site/torch/lib"
for pkg in "$site"/nvidia/*; do
    [[ ! -d "$pkg/lib" ]] || export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$pkg/lib"
    [[ ! -d "$pkg/include" ]] || export CPLUS_INCLUDE_PATH="${CPLUS_INCLUDE_PATH:-}:$pkg/include"
done
uv pip install --python nano-env/bin/python -c bench/nano-constraints.txt \
    --index https://download.pytorch.org/whl/cu129 --index-strategy unsafe-best-match \
    cmake ninja scikit-build-core pybind11 setuptools wheel packaging \
    'ray[cgraph]==2.54.0' 'transformers==4.57.6' xxhash scipy nvtx
nano-env/bin/python -c 'import torch; assert (torch.__version__, torch.version.cuda)==("2.10.0+cu129","12.9")'
nano-env/bin/python bench/arm-nano-profiler.py
nano_fa3="https://github.com/windreamer/flash-attention3-wheels/releases/download/2026.03.16-4d76052/flash_attn_3-3.0.0%2B20260316.cu129torch2100cxx11abitrue.71bf77-cp39-abi3-linux_x86_64.whl#sha256=186595796ffab2449f57c429ca9da94ebf081a5c84bad9f4ca9c49c36d3ebe48"
uv pip install --python nano-env/bin/python --no-deps "$nano_fa3"
uv pip install --python nano-env/bin/python --no-build-isolation --no-deps ./nano
CMAKE_ARGS=-DBUILD_INTRA_OPS=ON uv pip install --python nano-env/bin/python \
    --no-build-isolation --no-deps ./slime
nano-env/bin/python -c 'import torch, dlslime, flash_attn_interface; from nanodeploy import LLM'
unset LD_LIBRARY_PATH CPLUS_INCLUDE_PATH

# vLLM uses a different Torch/CUDA ABI and its own FA3 extension.
uv venv --system-site-packages --python "$(readlink -f nano-env/bin/python)" vllm-env
export PATH="$PWD/vllm-env/bin:/usr/local/cuda-13.0/bin:$PATH"
export CUDA_HOME=/usr/local/cuda-13.0 CUDACXX=/usr/local/cuda-13.0/bin/nvcc
uv pip install --python vllm-env/bin/python --index https://download.pytorch.org/whl/cu130 \
    'torch==2.14.0' 'torchvision==0.29.0' 'torchaudio==2.11.0'
wheel_base=https://wheels.vllm.ai/b8c04dd3b455affd8d91f0ab436b815491c9af38
uv pip install --python vllm-env/bin/python --no-deps \
    "$wheel_base/vllm-0.33.0rc1.dev454%2Bgb8c04dd3b-cp38-abi3-manylinux_2_28_x86_64.whl"
uv pip install --python vllm-env/bin/python -c bench/vllm-constraints.txt \
    -r vllm/requirements/common.txt cmake ninja 'flashinfer-python==0.7.2.post1' \
    'apache-tvm-ffi==0.1.11' 'nvidia-cudnn-frontend==1.33.0' \
    'nvidia-cutlass-dsl[cu13]==4.8.0' 'quack-kernels==0.6.5' scipy nvtx numba
sed -i '/^    set(FA3_GEN_SRCS /a\    list(FILTER FA3_GEN_SRCS INCLUDE REGEX "flash_fwd_hdim(128|256)_bf16_")' fa3/CMakeLists.txt
sed -i '/^    target_compile_definitions(_vllm_fa3_C PRIVATE/a\        FLASHATTENTION_DISABLE_HDIM64\n        FLASHATTENTION_DISABLE_HDIM96\n        FLASHATTENTION_DISABLE_HDIM192\n        FLASHATTENTION_DISABLE_HDIMDIFF64\n        FLASHATTENTION_DISABLE_HDIMDIFF192\n        FLASHATTENTION_DISABLE_FP16\n        FLASHATTENTION_DISABLE_FP8' fa3/CMakeLists.txt
cmake -S fa3 -B fa3/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCUDA_ARCHS=9.0 \
    -DVLLM_PYTHON_EXECUTABLE="$PWD/vllm-env/bin/python" -DNVCC_THREADS=1
cmake --build fa3/build --target _vllm_fa3_C -j "$MAX_JOBS"
cp fa3/build/_vllm_fa3_C*.so vllm/vllm/vllm_flash_attn/
vllm-env/bin/python - <<'PY'
import sysconfig
from pathlib import Path

wheel = Path(sysconfig.get_path("purelib")) / "vllm"
checkout = Path("vllm/vllm")
for item in wheel.rglob("*"):
    if item.is_file() and "__pycache__" not in item.parts:
        dest = checkout / item.relative_to(wheel)
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.symlink_to(item.resolve())
PY
PYTHONPATH="$PWD/vllm" vllm-env/bin/python - <<'PY'
import torch
import vllm._C_stable_libtorch
import vllm.vllm_flash_attn._vllm_fa3_C
from quack.compile_utils import make_fake_tensor

assert torch.version.cuda == "13.0"
assert "row_split_counts" in str(torch.ops._vllm_fa3_C.get_scheduler_metadata.default._schema)
PY

model_url=https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507-FP8/resolve/61c2ee12e2e018cd6cdcaa3713e6ffd19e7b8086
mkdir -p model
for file in config.json generation_config.json tokenizer_config.json tokenizer.json merges.txt vocab.json; do
    curl -fsSL --retry 3 "$model_url/$file" -o "model/$file"
done
vllm-env/bin/python - <<'PY'
import json
from pathlib import Path

path = Path("model/config.json")
config = json.loads(path.read_text())
original = config["max_position_embeddings"]
assert original == 262144
config["rope_scaling"] = {
    "rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": original,
}
config["max_position_embeddings"] = original * 4
path.write_text(json.dumps(config, indent=2) + "\n")
PY
printf "%s\n" "$vllm_ref" "$fa_ref" > revisions.txt
sha256sum vllm/vllm/vllm_flash_attn/_vllm_fa3_C*.so > fa3.sha256
rm -rf fa3 nano slime /root/.cache/uv
