# SPDX-License-Identifier: Apache-2.0

import sys
from dataclasses import replace
from types import ModuleType, SimpleNamespace

import pytest
import torch

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.head_tp_layout import LayoutChange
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


def test_recycled_recurrent_block_needs_zeroing_before_packed_prefill():
    pool = BlockPool(2, False, 80)
    recurrent = pool.get_new_blocks(1)
    cache = torch.zeros(2, 80, 4, dtype=torch.bfloat16)
    # A finite FP32 recurrent state can be a BF16 NaN when its pooled storage
    # becomes an attention page.
    fp32_value = torch.tensor(0x3F807FC1, dtype=torch.int32).view(torch.float32)
    assert torch.isfinite(fp32_value)
    cache[recurrent[0].block_id].view(torch.float32).fill_(fp32_value)
    pool.free_blocks(recurrent)
    (block,) = pool.get_new_blocks(1)

    change = LayoutChange(
        "pack", 1, "short", 1, (block.block_id,), (), 0, (1, 0), (), 2
    )
    weights = torch.zeros(80)
    weights[:26] = 1 / 26
    cache[block.block_id, :26] = 1
    # A full FA3 value tile can still include masked lanes in the PV multiply.
    assert (weights @ cache[block.block_id].float()).isnan().tolist() == [
        True,
        False,
        True,
        False,
    ]

    cache[list(change.new_packed_blocks)] = 0
    cache[block.block_id, :26] = 1
    torch.testing.assert_close(weights @ cache[block.block_id].float(), torch.ones(4))


def test_layout_growth_only_clears_the_new_suffix():
    pack = LayoutChange("pack", 0, "long", 1, (4, 9), (), 0, (0, 1), (), None)
    grow = replace(pack, action="grow", packed=(4, 9, 6), grown_pages=1)
    assert pack.new_packed_blocks == (4, 9)
    assert grow.new_packed_blocks == (6,)
    assert replace(grow, grown_pages=0).new_packed_blocks == ()
    assert replace(grow, action="drop").new_packed_blocks == ()
