# SPDX-License-Identifier: Apache-2.0
"""Run with torchrun --standalone --nproc-per-node=4. CPU Gloo, no model weights."""

import argparse
from types import SimpleNamespace

import torch
import torch.distributed as dist

from vllm import SamplingParams
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.head_tp_storage import PackedKVCoordinator
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.head_tp_config import HeadTPConfig
from vllm.v1.head_tp_layout import LayoutVersions
from vllm.v1.kv_cache_interface import FullAttentionSpec
from vllm.v1.request import Request, RequestStatus


class AdmissionManager(SimpleNamespace):
    requires_packed_kv = KVCacheManager.requires_packed_kv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batched", action="store_true")
    batch = parser.parse_args().batched
    dist.init_process_group("gloo")
    rank = dist.get_rank()
    assert dist.get_world_size() == 4
    pool = BlockPool(16, False, 256)
    initial_free = pool.get_num_free_blocks()
    spec = FullAttentionSpec(
        block_size=256, num_kv_heads=4, head_size=128, dtype=torch.bfloat16
    )
    manager = AdmissionManager(
        block_pool=pool,
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[SimpleNamespace(kv_cache_spec=spec)]
        ),
        coordinator=SimpleNamespace(
            single_type_managers=[SimpleNamespace(block_size=256, kv_cache_spec=spec)]
        ),
        max_model_len=3072,
        packed_request=None,
        packed_capacity=0,
        packed_slots={},
    )
    options = {
        "enabled": True,
        "admission": "load",
        "tp_sizes": [2, 4],
        "head_splits": [[1, 3], [3, 1]],
    }
    if batch:
        options["max_packed_requests"] = 2
    config = SimpleNamespace(
        additional_config={"head_tp": options},
        kv_transfer_config=None,
        parallel_config=SimpleNamespace(
            data_parallel_size=4,
            data_parallel_external_lb=False,
            data_parallel_hybrid_lb=False,
            enable_elastic_ep=False,
        ),
    )
    scheduler = SimpleNamespace(requests={}, running=[], kv_cache_manager=manager)
    changes = []
    versions = LayoutVersions()

    def record_worker_rpc(method, args):
        assert method == "change_head_tp_layout"
        (change,) = args
        if not batch:
            assert rank in change.members
        versions.check(change)
        versions.acknowledge(change)
        changes.append(change.action)

    engine = SimpleNamespace(
        scheduler=scheduler,
        dp_rank=rank,
        dp_size=4,
        dp_group=dist.group.WORLD,
        collective_rpc=record_worker_rpc,
        publish_dp_lb_stats=True,
        vllm_config=config,
    )
    coordinator = PackedKVCoordinator(engine, HeadTPConfig.from_options(options, 4))

    if batch:
        # The same owner and least-loaded helper hold two leases. A third
        # forced request must wait, and can reuse the first slot after abort.
        def submit(name, counts):
            params = SamplingParams(max_tokens=8, extra_args={"head_tp_heads": counts})
            scheduler.requests[name] = Request(name, [1] * 1020, params, None)
            manager.head_tp_offers[name] = None

        if rank == 0:
            submit("A", [1, 3])
            submit("B", [3, 1])
        # Pin background demand to ranks 2/3 to keep both requests on (0,1).
        if rank >= 2:
            scheduler.running.append(
                Request("dense", [1] * 1020, SamplingParams(max_tokens=8), None)
            )
        coordinator.confirm_offers()
        a, b = coordinator.leases[:2]
        assert (a.request, b.request) == ("A", "B") and a.members == b.members == (0, 1)
        assert a.member_pages == (2, 4) and b.member_pages == (4, 2)
        assert pool.get_num_free_blocks() == initial_free - (6 if rank < 2 else 0)
        if rank == 0:
            assert manager.packed_slots == {"A": (0, 1280), "B": (1, 1280)}
            submit("C", [2, 2])
        coordinator.confirm_offers()
        if rank == 0:
            assert "C" in manager.head_tp_offers
            del scheduler.requests["A"]
        coordinator.confirm_offers()
        assert coordinator.leases[0].request == "C" and coordinator.leases[1] is b
        if rank == 0:
            assert set(manager.packed_slots) == {"B", "C"}
            scheduler.requests.clear()
        coordinator.confirm_offers()
        assert pool.get_num_free_blocks() == initial_free and not manager.packed_slots
        dist.destroy_process_group()
        return

    def offer(width):
        request_id = f"r{rank}"
        params = SamplingParams(max_tokens=8, extra_args={"head_tp_size": width})
        scheduler.requests[request_id] = Request(request_id, [1] * 1020, params, None)
        manager.head_tp_offers[request_id] = None

    if rank in (1, 3):
        offer(2)
    coordinator.confirm_offers()
    assert coordinator.leases[1].members == (1, 0)
    assert coordinator.leases[3].members == (3, 2)
    assert pool.get_num_free_blocks() == initial_free - 3

    # A still-queued fallback must release its provisional helper immediately.
    if rank == 0:
        req = Request(
            "optional",
            [1] * 512,
            SamplingParams(max_tokens=8),
            None,
            head_tp_proposed=True,
            head_tp_members=(0, 2),
            head_tp_ticket=9,
        )
        scheduler.requests[req.request_id] = req
        manager.head_tp_offers[req.request_id] = None
    coordinator.confirm_offers()
    if rank == 0:
        work = coordinator.route_work()
        assert work.dense == 512 and work.tickets == ((0, 9),)
        req.status = RequestStatus.RUNNING
        scheduler.running.append(req)
        assert coordinator.route_work() == work
        scheduler.running.clear()
        del scheduler.requests[req.request_id]
        assert coordinator.route_work().dense == 0

    if rank == 0:
        offer(4)
    if rank == 1:
        scheduler.requests.clear()
    coordinator.confirm_offers()
    assert coordinator.leases[0].request is None
    assert coordinator.leases[3].request == "r3"
    assert pool.get_num_free_blocks() == initial_free - (3 if rank in (2, 3) else 0)

    # Release the other pair, without re-submitting rank zero's required offer.
    if rank == 3:
        scheduler.requests.clear()
    coordinator.confirm_offers()
    assert coordinator.leases[0].members == (0, 1, 2, 3)
    assert pool.get_num_free_blocks() == initial_free - 2
    if rank == 0:
        scheduler.requests.clear()
    coordinator.confirm_offers()
    assert pool.get_num_free_blocks() == initial_free
    assert not any(lease.request for lease in coordinator.leases)
    assert changes == ["pack", "drop", "pack", "drop"]
    for counts in ((1, 3), (3, 1)):
        if rank == 2:
            params = SamplingParams(
                max_tokens=8, extra_args={"head_tp_heads": list(counts)}
            )
            scheduler.requests["unequal"] = Request("unequal", [1] * 1020, params, None)
            manager.head_tp_offers["unequal"] = None
        coordinator.confirm_offers()
        lease = coordinator.leases[2]
        assert lease.members == (2, 0) and lease.head_counts == counts
        pages = (2, 4) if counts == (1, 3) else (4, 2)
        assert lease.member_pages == pages
        local = pages[lease.members.index(rank)] if rank in lease.members else 0
        assert pool.get_num_free_blocks() == initial_free - local
        if rank == 2:
            loads = [0.0] * 4
            coordinator.route_work().distribute(loads, 2)
            assert loads == [1020 * counts[1] / 4, 0, 1020 * counts[0] / 4, 0]
            scheduler.requests.clear()
        coordinator.confirm_offers()
        assert pool.get_num_free_blocks() == initial_free

    # An executable frontend plan survives a different engine load snapshot.
    # If its helper runs out of pages, a forced request can use another helper.
    if rank == 3:
        scheduler.running.append(
            Request("dense", [1] * 1020, SamplingParams(max_tokens=8), None)
        )
    for blocked_helper in (False, True):
        held = pool.get_new_blocks(initial_free) if blocked_helper and rank == 3 else []
        if rank == 0:
            params = SamplingParams(max_tokens=8, extra_args={"head_tp_heads": [1, 3]})
            scheduler.requests["planned"] = Request(
                "planned",
                [1] * 1020,
                params,
                None,
                head_tp_proposed=True,
                head_tp_members=(0, 3),
                head_tp_head_counts=(1, 3),
            )
            manager.head_tp_offers["planned"] = None
        coordinator.confirm_offers()
        lease = coordinator.leases[0]
        assert lease.members == (0, 1 if blocked_helper else 3)
        assert lease.head_counts == (1, 3) and lease.member_pages == (2, 4)
        if rank == 0:
            scheduler.requests.clear()
        coordinator.confirm_offers()
        pool.free_blocks(held)
        assert pool.get_num_free_blocks() == initial_free
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
