#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

image=${VAST_H100_IMAGE:-}
template=${VAST_H100_TEMPLATE_HASH:-}
filters='num_gpus=2 gpu_name=H100_SXM bw_nvlink>0 cuda_vers>=13.0 direct_port_count>=1'
case "${1:-}" in
    --print-image)
        printf '%s\n' "$image"
        exit 0
        ;;
    --create-template)
        image=${2:?Usage: rent_h100.sh --create-template REGISTRY/IMAGE:RELEASE_TAG}
        name=${image%:*}
        tag=${image##*:}
        if [[ $# != 2 || $name == "$image" || ! $tag =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.-]*$ ||
              $tag == latest || $name == *@* ]]; then
            printf '%s\n' 'Specify a versioned image tag for the template.' >&2
            exit 2
        fi
        exec vastai create template --name "Head-TP H100 $tag" --image "$name" --image_tag "$tag" \
            --ssh --direct --disk_space 80 --search_params "$filters" \
            --env '-e HEADTP_WORKDIR=/workspace/headtp -e HF_HUB_OFFLINE=1' \
            --desc 'Dual H100 SXM benchmark with prebuilt FA3, NanoCP and PyTorch Profiler'
        ;;
    -h|--help)
        printf '%s\n' 'Usage: rent_h100.sh OFFER_ID [Vast create-instance options]' \
            '       rent_h100.sh --create-template REGISTRY/IMAGE:RELEASE_TAG' \
            '       rent_h100.sh --print-image' \
            'Set VAST_H100_TEMPLATE_HASH, or VAST_H100_IMAGE to the published benchmark image.'
        exit 0
        ;;
    ''|*[!0-9]*)
        printf '%s\n' 'Expected a numeric Vast offer ID for two H100 GPUs.' >&2
        exit 2
        ;;
esac

offer=$1
shift
if [[ -n $template ]]; then
    settings=(--template_hash "$template")
elif [[ -n $image ]]; then
    settings=(--image "$image" --ssh --direct)
else
    printf '%s\n' 'Set VAST_H100_TEMPLATE_HASH or VAST_H100_IMAGE first.' >&2
    exit 2
fi
command -v jq >/dev/null || { printf '%s\n' 'jq is required.' >&2; exit 1; }
response=$(vastai create instance "$offer" "${settings[@]}" --disk 80 \
    --cancel-unavail --label h100-head-tp --raw "$@")
jq '{success, new_contract}' <<< "$response"
jq -e '.success == true' <<< "$response" >/dev/null
