"""torchrun --standalone --nproc-per-node=4 check_group_decode.py"""

import argparse
import os

import torch
import torch.distributed as dist

from vllm.v1.worker.gpu.head_tp_decode import DecodePolicy, DecodeRow
from vllm.v1.worker.gpu.head_tp_group import GroupHeadTPDecode


class StagedCollectives(GroupHeadTPDecode):
    """Exercise CUDA attention on logical ranks using host Gloo transport."""

    def _gather(self, packet):
        return super()._gather(packet.cpu()).to(packet.device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staged-gloo", action="store_true")
    parser.add_argument(
        "--unequal",
        action="store_true",
        help="Exercise TP2 1+3, 3+1 and 2+2 on one graph",
    )
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    device_index = rank % torch.cuda.device_count() if args.staged_gloo else rank
    torch.cuda.set_device(device_index)
    dist.init_process_group("gloo" if args.staged_gloo else "nccl")
    world = dist.get_world_size()
    if world not in (2, 4, 6):
        raise ValueError("the test fixtures cover two, four or six logical ranks")
    device = torch.device("cuda", device_index)
    h, g, d, block = 4, 8, 128, 256
    cache = torch.zeros(8, h, block, 2 * d, dtype=torch.bfloat16, device=device)
    decode_cls = StagedCollectives if args.staged_gloo else GroupHeadTPDecode
    decode = decode_cls(
        [cache],
        h * g,
        5 * block,
        2,
        5 * block,
        4,
        DecodePolicy({"tile": "work"}),
        rank,
        dist.group.WORLD,
        None,
        shard_slots=3 if args.unequal else None,
    )
    # Row 0 is ordinary local decode, row 1 is packed on its owner.
    table = torch.tensor([[7] * 5, [0] * 5], device=device, dtype=torch.int32)
    slots = torch.tensor([7 * block, -1], device=device, dtype=torch.long)

    def tensor(*shape):
        return torch.randn(*shape, device=device, dtype=torch.bfloat16)

    q, k, v = tensor(2, h * g, d), tensor(2, h, d), tensor(2, h, d)
    output = torch.empty(3, h * g, d, device=device, dtype=q.dtype)
    scale = d**-0.5

    def forward():
        decode.write_decode_kv(k, v, cache, slots)
        decode.forward(q, k, v, cache, output, scale, local_kv_written=True)

    decode.prepare_decode_metadata(2)
    forward()
    graph = None
    if not args.staged_gloo:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            forward()

    phases = {
        2: [[(1, 0)]],
        4: [[(1, 3), (2, 0)], [(3, 0, 2, 1)], [(0, 2)]],
        6: [[(5, 2, 4, 0), (1, 3)]],
    }[world]
    if args.unequal and world == 2:
        phases = [[(1, 0)], [(0, 1)], [(0, 1)]]
    prompt = 4 * block - 1
    for phase, groups in enumerate(phases):
        members = next((m for m in groups if rank in m), ())
        owner = members[0] if members else None
        counts = (h // len(members),) * len(members) if members else ()
        if args.unequal and world == 2:
            counts = ((1, 3), (3, 1), (2, 2))[phase]
        elif args.unequal and len(members) == 2:
            counts = (1, 3) if owner % 2 else (3, 1)
        request = f"packed-{owner}"
        cache.zero_()
        if members:
            # Distinct physical page order per rank exposes accidental remote page IDs.
            physical = list(range(1, 5))
            offset = rank % len(physical)
            physical = physical[offset:] + physical[:offset]
            needed = (
                ((prompt + 3 + block - 1) // block) * counts[members.index(rank)]
                + h
                - 1
            ) // h
            physical = physical[:needed]
            decode.change_layout(
                "pack", owner, request, physical, [], 0, members, counts
            )
        histories = {}
        for m in groups:
            torch.manual_seed(700 + 17 * phase + m[0])
            histories[m[0]] = (
                tensor(prompt + 3, h * g, d),
                tensor(prompt + 3, h, d),
                tensor(prompt + 3, h, d),
            )
        is_owner = rank == owner

        def ref(i, history):
            queries, keys, values = history
            scores = (
                torch.einsum(
                    "hgd,thd->hgt",
                    queries[i].reshape(h, g, d).float(),
                    keys[: i + 1].float(),
                )
                * scale
            )
            return torch.einsum(
                "hgt,thd->hgd", scores.softmax(-1), values[: i + 1].float()
            ).reshape(h * g, d)

        def routes(pos, n, groups):
            return [
                (pos, n) if any(r == m[0] for m in groups) else (-1, 0)
                for r in range(world)
            ]

        cnt = prompt if is_owner else 1
        rows = [DecodeRow(request, 0)] if is_owner else []
        decode.stage(
            rows,
            None,
            cnt,
            table,
            counts=[cnt] if is_owner else [],
            mixed=True,
            routes=routes(0, prompt, groups),
        )
        if is_owner:
            q0, k0, v0 = (t[:cnt] for t in histories[owner])
        else:
            q0, k0, v0 = q[:1], k[:1], v[:1]
        prefill = decode.forward(
            q0, k0, v0, cache, torch.empty_like(q0), scale, local_kv_written=True
        )
        if is_owner:
            torch.testing.assert_close(
                prefill[-1].float(),
                ref(prompt - 1, histories[owner]),
                atol=0.006,
                rtol=0.015,
            )
        for pos in range(prompt, prompt + 3):
            rows = [DecodeRow("dense", 0)]
            if is_owner:
                rows.append(DecodeRow(request, pos))
                for dest, src in zip((q, k, v), histories[owner]):
                    dest[1].copy_(src[pos])
            lens = torch.tensor([1, pos + 1], device=device, dtype=torch.int32)
            decode.stage(
                rows,
                lens,
                2,
                table,
                counts=[1] * len(rows),
                mixed=False,
                routes=routes(pos, 1, groups),
                table_revision=phase,
            )
            if graph is None:
                forward()
            else:
                graph.replay()
            torch.testing.assert_close(
                output[0], v[0].repeat_interleave(g, 0), atol=0, rtol=0
            )
            if is_owner:
                torch.testing.assert_close(
                    output[1].float(),
                    ref(pos, histories[owner]),
                    atol=0.006,
                    rtol=0.015,
                )
        if members:
            heads = counts[members.index(rank)]
            first = sum(counts[: members.index(rank)])
            positions = torch.arange(prompt + 3, device=device)
            stored = cache.view(-1, block, 2 * d)[
                decode.shard_table[positions // block].long(),
                (positions % block)[:, None],
            ]
            expected = torch.cat(histories[owner][1:], -1)[:, first : first + heads]
            torch.testing.assert_close(stored, expected, atol=0, rtol=0)
            decode.change_layout("drop", owner, request, [], [], 0, members)
    dist.barrier()
    if rank == 0:
        print(
            f"passed: groups={phases}, transport={dist.get_backend()}, "
            f"graph={graph is not None}",
            flush=True,
        )
    if graph is not None:
        torch.cuda.synchronize()
        graph.reset()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
