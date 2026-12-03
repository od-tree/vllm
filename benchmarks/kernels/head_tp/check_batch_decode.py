# SPDX-License-Identifier: Apache-2.0
"""torchrun --standalone --nproc-per-node=2 check_batch_decode.py"""

import argparse
import os

import torch
import torch.distributed as dist

from vllm.v1.worker.gpu.head_tp_batch import UniformBatchDecode, VariableBatchDecode
from vllm.v1.worker.gpu.head_tp_decode import DecodePolicy, DecodeRow


class HostTransport:
    def _gather(self, packet):
        result = super()._gather(packet.cpu())
        return result.to(packet.device)


class StagedUniform(HostTransport, UniformBatchDecode):
    pass


class StagedVariable(HostTransport, VariableBatchDecode):
    pass


def check(backend, counts, rank, device):
    h, g, d, block = 4, 8, 128, 256
    world = dist.get_world_size()
    staged = dist.get_backend() == "gloo"
    b = 3
    cache = torch.zeros(9, h, block, 2 * d, dtype=torch.bfloat16, device=device)
    model = backend(
        [cache],
        h * g,
        3 * block,
        b,
        3 * block,
        4,
        DecodePolicy({"tile": "work"}),
        rank,
        dist.group.WORLD,
        None,
        per_request_heads=max(max(c) for c in counts),
        slot_limit=2,
    )

    def rand(*shape):
        return torch.randn(*shape, dtype=cache.dtype, device=device)

    q, k, v = rand(b, h * g, d), rand(b, h, d), rand(b, h, d)
    out = torch.empty_like(q)
    slots = torch.full((b,), -1, device=device, dtype=torch.long)
    dense_table = torch.zeros(b, 3, device=device, dtype=torch.int32)
    scale = d**-0.5

    def run():
        model.write_decode_kv(k, v, cache, slots)
        model.forward(q, k, v, cache, out, scale, local_kv_written=True)

    model.prepare_decode_metadata(b)
    run()
    graph = None
    if not staged:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
    # In DP4 the two owners share rank 3; rank 0 has only ordinary work.
    groups = [(1, 0), (1, 0)] if world == 2 else [(1, 3), (2, 3)]
    slot_a, slot_b = groups[0][0] * 2, groups[1][0] * 2 + 1
    leases = {
        "A": (slot_a, groups[0], counts[0]),
        "B": (slot_b, groups[1], counts[1]),
        "C": (slot_a, groups[0], counts[0]),
    }
    pages = {slot_a: ([1, 3, 5] if rank == 1 else [5, 3, 1]), slot_b: [6, 2, 4]}
    histories = {}
    pos = {}
    for i, name in enumerate(leases):
        torch.manual_seed(8201 + i)
        histories[name] = (rand(520, h * g, d), rand(520, h, d), rand(520, h, d))
        pos[name] = 0

    def transition(action, name):
        slot, members, heads = leases[name]
        model.change_layout(
            action,
            members[0],
            name,
            pages[slot] if action == "pack" and rank in members else [],
            [],
            0,
            members,
            heads,
            slot,
        )

    def step(names, ns, mixed):
        ranges = [(-1, 0)] * (world * 2)
        dense_q, dense_k, dense_v = rand(1, h * g, d), rand(1, h, d), rand(1, h, d)
        qr, kr, vr = [dense_q], [dense_k], [dense_v]
        rows = [DecodeRow("ordinary", 0)]
        local_counts = [1]
        for name, n in zip(names, ns, strict=True):
            slot, members, _ = leases[name]
            start = pos[name]
            ranges[slot] = (start, n)
            if rank == members[0]:
                local_counts.append(n)
                rows.append(DecodeRow(name, start))
                for dest, src in zip((qr, kr, vr), histories[name], strict=True):
                    dest.append(src[start : start + n])
        nrows = sum(local_counts) if mixed else b
        slots[0] = 8 * block
        dense_table[0] = 8
        cache[8, :, 0] = torch.cat((dense_k[0], dense_v[0]), -1)
        lens = torch.tensor(
            [r.position + 1 for r in rows], device=device, dtype=torch.int32
        )
        model.stage(
            rows,
            lens,
            nrows,
            dense_table,
            counts=local_counts,
            mixed=mixed,
            routes=ranges,
            table_revision=1,
        )
        if mixed:
            xx, kk, vv = (torch.cat(parts) for parts in (qr, kr, vr))
            result = model.forward(
                xx, kk, vv, cache, torch.empty_like(xx), scale, local_kv_written=True
            )
        else:
            for dst, parts in zip((q, k, v), (qr, kr, vr), strict=True):
                dst[: len(rows)].copy_(torch.cat(parts))
            if graph is None:
                run()
            else:
                graph.replay()
            result = out
        torch.testing.assert_close(
            result[0], dense_v[0].repeat_interleave(g, 0), rtol=0, atol=0
        )
        cursor = 1
        for name, n in zip(names, ns, strict=True):
            pos[name] += n
            end = pos[name]
            queries, keys, values = histories[name]
            slot, members, heads = leases[name]
            if rank == members[0]:
                logits = (
                    torch.einsum(
                        "hgd,thd->hgt",
                        queries[end - 1].view(h, g, d).float(),
                        keys[:end].float(),
                    )
                    * scale
                )
                ref = torch.einsum(
                    "hgt,thd->hgd", logits.softmax(-1), values[:end].float()
                )
                torch.testing.assert_close(
                    result[cursor + n - 1].float().view_as(ref),
                    ref,
                    atol=0.006,
                    rtol=0.015,
                )
                cursor += n
            if rank not in members:
                continue
            ordinal = members.index(rank)
            t = torch.arange(end, device=device)
            table = model.shards[slot].table
            stored = cache.view(-1, block, 2 * d)[
                table[t // block].long(), (t % block)[:, None]
            ]
            begin = sum(heads[:ordinal])
            ref = torch.cat((keys[:end], values[:end]), -1)[
                :, begin : begin + heads[ordinal]
            ]
            torch.testing.assert_close(stored, ref, atol=0, rtol=0)

    transition("pack", "A")
    transition("pack", "B")
    step(["A", "B"], [255, 509], True)
    step(["B", "A"], [1, 1], False)
    step(["A", "B"], [1, 1], False)
    transition("drop", "A")
    transition("pack", "C")
    step(["C", "B"], [19, 1], True)
    step(["B", "C"], [1, 1], False)
    step(["B"], [1], False)
    transition("drop", "B")
    transition("drop", "C")
    torch.cuda.synchronize()
    if graph is not None:
        graph.reset()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staged-gloo", action="store_true")
    staged = parser.parse_args().staged_gloo
    rank = int(os.environ["LOCAL_RANK"])
    index = rank % torch.cuda.device_count() if staged else rank
    torch.cuda.set_device(index)
    dist.init_process_group("gloo" if staged else "nccl")
    assert dist.get_world_size() in (2, 4)
    device = torch.device("cuda", index)
    uniform = StagedUniform if staged else UniformBatchDecode
    variable = StagedVariable if staged else VariableBatchDecode
    check(uniform, [(2, 2), (2, 2)], rank, device)
    check(variable, [(1, 3), (3, 1)], rank, device)
    check(variable, [(2, 2), (3, 1)], rank, device)
    dist.destroy_process_group()
    print(
        f"rank {rank}: multi-request decode, chunked prefill and slot reuse passed",
        flush=True,
    )


if __name__ == "__main__":
    main()
