# SPDX-License-Identifier: Apache-2.0
"""Compare two-rank one-layer BF16 FA3 decode with NCCL and direct P2P writes.

Run: torchrun --standalone --nproc-per-node=2 check_p2p_direct_write.py
The FA3 extension must include SM90 BF16 head dimension 256.
"""

import argparse
import math
import os
from statistics import median

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.head_tp_decode import DecodePolicy, HeadTPDecode
from vllm.v1.worker.gpu.head_tp_group import shard_block_table
from vllm.v1.worker.gpu.head_tp_kernels import receive


@triton.jit
def _publish(
    packet,
    pos_ptr,
    local_table,
    peer_table,
    local_q,
    local_kv,
    peer_q,
    peer_kv,
    BLOCK: tl.constexpr,
    QUERY: tl.constexpr,
    KV: tl.constexpr,
    TILE: tl.constexpr,
):
    head = tl.program_id(0)
    i = tl.arange(0, TILE)
    pos = tl.load(pos_ptr)
    q = tl.load(packet + head * (QUERY + KV) + i, i < QUERY, other=0)
    kv = tl.load(packet + head * (QUERY + KV) + QUERY + i, i < KV, other=0)
    if head == 0:
        page = tl.load(local_table + pos // BLOCK).to(tl.int64)
        token = (page * BLOCK + pos % BLOCK) * KV
        tl.store(local_q + i, q, i < QUERY)
        tl.store(local_kv + token + i, kv, i < KV)
    else:
        page = tl.load(peer_table + pos // BLOCK).to(tl.int64)
        token = (page * BLOCK + pos % BLOCK) * KV
        tl.store(peer_q + i, q, i < QUERY)
        tl.store(peer_kv + token + i, kv, i < KV)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--replays", type=int, default=100)
    parser.add_argument("--transport", choices=("nccl", "p2p", "both"), default="both")
    args = parser.parse_args()
    block = args.block_size
    if block < 16 or block % 16 or args.replays < 1:
        parser.error("block size must be a positive multiple of 16 and replays > 0")
    if int(os.environ["WORLD_SIZE"]) != 2:
        parser.error("run on two processes with two CUDA GPUs visible to both")
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dtype = torch.bfloat16
    dist.init_process_group("nccl", device_id=device)
    cpu = dist.new_group(backend="gloo")
    result = {}
    g, d = 8, 256
    kv_shape = (4, 2, block, 2 * d)
    q_shape = (1, g, d)
    out_shape = (2, g, d)
    # Exercise a noncontiguous physical assignment and a logical page crossing.
    head_ids = torch.arange(2, dtype=torch.int32, device=device)
    tables = tuple(
        shard_block_table(
            torch.tensor(pages, dtype=torch.int32, device=device), head_ids, 1
        ).flatten()
        for pages in ([3, 1], [2, 1])
    )
    table, peer_table = tables[rank], tables[1 - rank]
    positions = [block - 1, block, block + 1, 2 * block, 2 * block + 1]
    seed = torch.Generator().manual_seed(117)
    history = torch.randn(positions[0], 2, 2 * d, dtype=dtype, generator=seed).to(
        device
    )
    packets = torch.randn(len(positions), 2, g + 2, d, dtype=dtype, generator=seed).to(
        device
    )
    packet = torch.zeros_like(packets[0])
    expected_cache = torch.zeros(kv_shape, dtype=dtype, device=device)
    expected_flat = expected_cache.view(-1, block, 2 * d)
    expected_flat[table[0], : positions[0]].copy_(history[:, rank])
    pos = torch.zeros(1, dtype=torch.int64, device=device)
    use_p2p = args.transport != "nccl"
    handle = None
    if use_p2p:
        if not torch.cuda.can_device_access_peer(rank, 1 - rank):
            raise RuntimeError("direct-write prototype requires bidirectional CUDA P2P")
        if symm_mem.get_backend(device) != "CUDA":
            symm_mem.set_backend("CUDA")
        kv_n, q_n, out_n = map(math.prod, (kv_shape, q_shape, out_shape))
        storage = symm_mem.empty(kv_n + q_n + out_n, dtype=dtype, device=device)
        handle = symm_mem.rendezvous(storage, dist.group.WORLD.group_name)
        cache, query, result_o = (
            storage.narrow(0, offset, math.prod(shape)).view(shape)
            for offset, shape in (
                (0, kv_shape),
                (kv_n, q_shape),
                (kv_n + q_n, out_shape),
            )
        )
        peer_cache = handle.get_buffer(1 - rank, kv_shape, dtype, 0)
        peer_query = handle.get_buffer(1 - rank, q_shape, dtype, kv_n)
        peer_o = handle.get_buffer(1 - rank, out_shape, dtype, kv_n + q_n)
    else:
        cache = torch.empty_like(expected_cache)
        query = torch.empty(q_shape, dtype=dtype, device=device)
        result_o = torch.empty(out_shape, dtype=dtype, device=device)
    partial_o = torch.empty_like(query)
    gathered_packet = packet.new_empty(4, g + 2, d)
    decode = HeadTPDecode(
        [cache],
        2 * g,
        4 * block,
        1,
        4 * block,
        1,
        DecodePolicy({}),
        rank,
        dist.group.WORLD,
        cpu,
        fa_version=3,
    )
    decode.table[0].copy_(table)
    decode.incoming.fill_(True)
    if not (decode.block == decode.kernel_page_size == block):
        raise RuntimeError("KV page must match the installed FA3 kernel")

    def stage(position):
        pos.fill_(position)
        decode.remote_pages.copy_(table[position // block : position // block + 1])
        decode.offset.fill_(position % block)
        decode.used[0] = position + 1
        decode.prepare_decode_metadata(0)

    def run(mode):
        if mode == "p2p":
            assert handle is not None
            if rank == 0:
                _publish[(2,)](
                    packet,
                    pos,
                    table,
                    peer_table,
                    query,
                    cache,
                    peer_query,
                    peer_cache,
                    block,
                    g * d,
                    2 * d,
                    triton.next_power_of_2(g * d),
                )
            handle.barrier(channel=0)
        else:
            dist.all_gather_into_tensor(gathered_packet, packet)
            receive(gathered_packet[rank : rank + 1], query, cache, decode)
        decode.paged_decode(
            query,
            cache.view(-1, block, 1, 2 * d)[..., :d],
            cache.view(-1, block, 1, 2 * d)[..., d:],
            d**-0.5,
            out=partial_o,
        )
        if mode == "p2p":
            if rank == 0:
                result_o[:1].copy_(partial_o)
            else:
                peer_o[1:].copy_(partial_o)
            handle.barrier(channel=1)
        else:
            dist.all_gather_into_tensor(result_o, partial_o)

    modes = ("nccl", "p2p") if args.transport == "both" else (args.transport,)
    for mode in modes:
        expected_cache.zero_()
        expected_flat[table[0], : positions[0]].copy_(history[:, rank])
        cache.copy_(expected_cache)
        stage(positions[0])
        if rank == 0:
            packet.copy_(packets[0])
        run(mode)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run(mode)
        torch.cuda.synchronize()
        dense = torch.zeros(
            (positions[-1] + 1, 2, 2 * d), dtype=torch.float32, device=device
        )
        dense[: positions[0]].copy_(history)
        result[mode] = []
        for step, p in enumerate(positions):
            stage(p)
            reference_packet = packets[step]
            if rank == 0:
                packet.copy_(reference_packet)
            expected_flat[table[p // block], p % block].copy_(
                reference_packet[rank, g:].flatten()
            )
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(cache, expected_cache, atol=0, rtol=0)
            if rank == 0:
                dense[p].copy_(reference_packet[:, g:].flatten(1))
                k, v = dense[: p + 1].split(d, dim=-1)
                logits = torch.einsum(
                    "hgd,thd->hgt", reference_packet[:, :g].float(), k
                )
                probs = (logits * d**-0.5).softmax(-1)
                ref = torch.einsum("hgt,thd->hgd", probs, v)
                torch.testing.assert_close(result_o.float(), ref, atol=0.005, rtol=0.01)
                result[mode].append(result_o.clone())
        samples = []
        for _ in range(3):
            dist.barrier()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(args.replays):
                graph.replay()
            end.record()
            end.synchronize()
            elapsed = torch.tensor(
                start.elapsed_time(end) * 1000 / args.replays, device=device
            )
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
            samples.append(elapsed.item())
        if rank == 0:
            print(
                f"{mode}: five validated replays, "
                f"slower-rank whole-graph {median(samples):.2f} us"
            )
        torch.cuda.synchronize()
        graph.reset()
    if rank == 0 and args.transport == "both":
        for actual, expected in zip(result["p2p"], result["nccl"], strict=True):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.cuda.synchronize()
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
