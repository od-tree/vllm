# SPDX-License-Identifier: Apache-2.0
import pytest

from vllm.v1.core.head_page_pool import HeadPagePool


@pytest.mark.parametrize("heads", [1, 2, 4])
def test_fa4_kernel_pages_alias_allocator_pages(heads):
    import torch

    from vllm.v1.attention.backends.fa4_paged_kv import expand_head_pages

    block_size, kernel_size = 1280, 128
    ratio = block_size // kernel_size
    physical = torch.arange(4 * heads * block_size * 2).view(4, heads, block_size, 2)
    # Compare the staged and eager head-table conversion to the same bytes.
    table = torch.tensor([[3 * heads + heads - 1, 1]], dtype=torch.int32)
    offsets = torch.arange(ratio, dtype=torch.int32)
    staged = torch.empty((1, 2 * ratio), dtype=torch.int32)
    expand_head_pages(table, offsets, 1301, kernel_size, out=staged)
    eager = expand_head_pages(table, offsets, 1301, kernel_size)
    assert eager.shape == (1, 11)
    assert torch.equal(eager, staged[:, :11])
    value = physical.view(-1, block_size, 1, 2)[..., 1:]
    kernel_value = value.unflatten(1, (ratio, kernel_size)).flatten(0, 1)
    assert kernel_value.data_ptr() == value.data_ptr()
    for subpage in range(10):
        start = subpage * kernel_size
        assert torch.equal(
            kernel_value[int(eager[0, subpage]), :, 0, 0],
            physical[3, -1, start : start + kernel_size, 1],
        )
    assert torch.equal(kernel_value[int(eager[0, 10])], value[1, :kernel_size])


def test_half_heads_freed_and_reused_without_owner_repacking():
    pool = HeadPagePool(5, 4)
    pool.reserve("original", 4)
    before = pool.page_table("original")
    assert len(pool.dense_blocks("original")) == 4
    pool.release("original", (2, 3))
    assert pool.page_table("original") == {h: before[h] for h in (0, 1)}
    assert pool.free_pages == 8 and pool.contiguous_groups == 0
    with pytest.raises(MemoryError):
        pool.reserve("new", 3)
    pool.reserve("new", 2)
    assert pool.dense_blocks("new") is None
    assert {p for ids in pool.page_table("new").values() for p in ids} == set(
        before[2] + before[3]
    )
    with pytest.raises(ValueError):
        pool.release("original", (0, 2))
    pool.release("new")
    pool.release("original")
    assert pool.contiguous_groups == 4 and pool.free_pages == 16


def test_partial_owner_can_grow_after_cutover():
    pool = HeadPagePool(4, 4)
    pool.reserve("r", 1)
    pool.release("r", (0, 1))
    kept = pool.page_table("r")
    pool.reserve("r", 3)
    assert all(pool.page_table("r")[h][:1] == kept[h] for h in (2, 3))
    assert pool.free_pages == 6


def test_reallocated_source_pages_do_not_alias_surviving_heads():
    import torch

    owner = HeadPagePool(3, 4)
    peer = HeadPagePool(3, 4)
    owner.reserve("r", 2)
    peer.reserve("r", 2, heads=(2, 3))
    source = owner.page_table("r")
    target = peer.page_table("r")
    cache = torch.arange(owner.num_pages * 12).reshape(owner.num_pages, 3, 4)
    original = cache.clone()
    remote = torch.zeros_like(cache)

    for h in (2, 3):
        remote[list(target[h])] = cache[list(source[h])]
    owner.release("r", heads=(2, 3))
    owner.reserve("new", 1)
    for ids in owner.page_table("new").values():
        cache[list(ids)] = -1
    for h in (0, 1):
        assert owner.page_table("r")[h] == source[h]
        torch.testing.assert_close(cache[list(source[h])], original[list(source[h])])
    for h in (2, 3):
        torch.testing.assert_close(remote[list(target[h])], original[list(source[h])])


def test_head_indexed_mixed_chunk_keeps_native_query_rows():
    import torch

    from vllm.v1.worker.gpu.head_page_attention import HeadPageBatch

    # Each head changes physical groups across its block boundary.
    table = torch.tensor([[[2, 5], [7, 3]], [[6, 4], [8, 9]]], dtype=torch.int32)
    cache = torch.arange(10 * 4 * 2, dtype=torch.float32).reshape(10, 4, 2)
    batch = HeadPageBatch(cache, table, False, 2, [6, 5], [2, 1], head_indexed=True)
    assert batch.table.shape == (2, 2, 2)
    assert batch.cu.tolist() == [0, 2, 3]
    assert not batch.reorder
    # Zero Q gives a uniform distribution over the visible prefix.
    q = torch.zeros(3, 4, 1)
    out = batch.attention(q, 3)
    expected = []
    for row, visible in ((0, 5), (0, 6), (1, 5)):
        values = cache[table[row].long(), :, 1].flatten(1)[:, :visible]
        expected.append(values.mean(1).repeat_interleave(2))
    torch.testing.assert_close(out.squeeze(-1), torch.stack(expected))
