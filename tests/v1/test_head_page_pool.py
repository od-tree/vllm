# SPDX-License-Identifier: Apache-2.0
import pytest

from vllm.v1.core.head_page_pool import HeadPagePool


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
