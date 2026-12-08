# SPDX-License-Identifier: Apache-2.0

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from vllm.v1.worker.gpu.head_tp_decode import DecodePolicy, HeadTPDecode
from vllm.v1.worker.gpu.head_tp_group import shard_block_table

pytestmark = pytest.mark.cpu_test


@pytest.mark.parametrize(
    ("heads", "length", "packed"), [(2, 26, False), (2, 1281, False), (1, 26, True)]
)
def test_prefill_passes_unit_page_table_stride(monkeypatch, heads, length, packed):
    # Exercise the mixed forward's actual attention entry without a CUDA device.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (9, 0))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _: SimpleNamespace(multi_processor_count=132),
    )
    block, dim = 1280, 256
    cache = torch.zeros(2, 2, block, 2 * dim, dtype=torch.bfloat16)
    decode = HeadTPDecode(
        [cache],
        16,
        2 * block,
        2,
        2 * block,
        8,
        DecodePolicy({}),
        0,
        None,
        None,
        fa_version=3,
    )
    address = (
        shard_block_table(torch.tensor([0], dtype=torch.int32), decode.head_ids, heads)
        if packed
        else torch.arange(4, dtype=torch.int32).view(2, 2)
    )
    expected = address[: (length + block - 1) // block].T
    query = torch.zeros(2, heads, 8, dim, dtype=torch.bfloat16)
    kv = torch.ones(2, heads, 2 * dim, dtype=torch.bfloat16) if packed else None

    def flash_call(q, k, v, *, block_table, **kwargs):
        torch.testing.assert_close(block_table, expected)
        assert block_table.stride(-1) == 1
        assert kwargs["seqused_k"].tolist() == [length] * heads
        assert kwargs["causal"]
        return q

    name = "vllm.vllm_flash_attn.flash_attn_interface"
    kernel = ModuleType(name)
    kernel.flash_attn_varlen_func = flash_call
    monkeypatch.setitem(sys.modules, name, kernel)
    actual = decode.attend_chunk(cache, dim**-0.5, query, address, length - 2, kv)
    torch.testing.assert_close(actual, query)
    if packed:
        torch.testing.assert_close(cache[0, 0, length - 2 : length], kv[:, 0])
