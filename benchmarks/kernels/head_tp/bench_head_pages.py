# SPDX-License-Identifier: Apache-2.0
"""Single-layer local GQA with native, aligned-head and fragmented-head pages."""

import argparse
import hashlib
import json
import statistics
from functools import partial
from pathlib import Path
from time import perf_counter

import torch

from vllm.v1.core.head_page_pool import HeadPagePool
from vllm.v1.worker.gpu.head_page_attention import HeadPageBatch

B, H, G, D = 256, 4, 8, 128
CASES = {
    # (total KV length including the current chunk, query length)
    "prefill": [(513, 513), (769, 257)],
    "decode": [(8193, 1), (259, 1), (517, 1), (311, 1)],
    "mixed": [(8193, 1), (777, 257), (513, 1), (263, 7)],
}


def timer(fn, repeats):
    graph = torch.cuda.CUDAGraph()
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        result = fn()
    for _ in range(10):
        graph.replay()
    torch.cuda.synchronize()
    gpu, host = [], []
    for _ in range(5):
        a, z = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        t = perf_counter()
        a.record()
        for _ in range(repeats):
            graph.replay()
        z.record()
        z.synchronize()
        host.append((perf_counter() - t) * 1e6 / repeats)
        gpu.append(a.elapsed_time(z) * 1000 / repeats)
    return (
        dict(gpu_us=statistics.median(gpu), host_us=statistics.median(host)),
        graph,
        result,
    )


def expected(q, histories, counts):
    # Reference uses chronological Q/K/V only and bottom-right causal masking.
    outs = []
    for qi, kv in zip(q.split(counts), histories):
        n, h, _ = kv.shape
        k, v = kv.float().split(D, dim=-1)
        # Bound reference memory independently of prefill length.
        for start in range(0, len(qi), 32):
            qq = qi[start : start + 32].float().view(-1, h, G, D)
            scores = torch.einsum("thgd,shd->thgs", qq, k) * D**-0.5
            positions = torch.arange(len(qq)) + n - len(qi) + start
            scores.masked_fill_(
                torch.arange(n)[None, :] > positions[:, None, None, None], -torch.inf
            )
            outs.append(
                torch.einsum("thgs,shd->thgd", scores.softmax(-1), v).reshape(
                    -1, H * G, D
                )
            )
    return torch.cat(outs)


def run(case, specs, device, seed, repeats, compare_head_indexed=False, fa_version=None):
    lengths, counts = map(list, zip(*specs))
    rng = torch.Generator().manual_seed(seed)
    histories = [
        torch.randn((n, H, 2 * D), generator=rng, dtype=torch.bfloat16) for n in lengths
    ]
    q = torch.randn((sum(counts), H * G, D), generator=rng, dtype=torch.bfloat16)
    digest = hashlib.sha256()
    for t in [q, *histories]:
        digest.update(t.view(torch.uint8).numpy().tobytes())
    reference = expected(q, histories, counts)
    q = q.to(device)
    now = torch.cat([kv[-c:] for kv, c in zip(histories, counts)]).to(device)
    k, v = [t.contiguous() for t in now.chunk(2, dim=-1)]
    blocks = [(n + B - 1) // B for n in lengths]
    total = sum(blocks)
    ids = [str(i) for i in range(len(lengths))]
    fa = fa_version or (
        3
        if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] == 9
        else 2
    )
    results = {}
    modes = ["native", "aligned", "fragmented"]
    if compare_head_indexed:
        if device.type == "cuda" and fa not in (3, 4):
            raise ValueError("head-indexed CUDA comparison requires patched FA3 or FA4")
        modes.extend(["aligned_indexed", "fragmented_indexed"])
    for mode in modes:
        cache = torch.full(
            ((2 * total + 1) * H, B, 2 * D), 9.0, dtype=torch.bfloat16, device=device
        )
        pool = HeadPagePool(2 * total + 1, H)
        if mode.startswith("fragmented"):
            pool.reserve("occupant", 2 * total)
            pool.release("occupant", (2, 3))
            assert pool.contiguous_groups == 0 and pool.free_pages == total * H
        if device.type == "cuda":
            torch.cuda.synchronize()
        t = perf_counter()
        if mode == "native":
            table = torch.zeros(len(ids), max(blocks), dtype=torch.int32)
            maps = []
            first = 1
            for i, n in enumerate(blocks):
                pages = torch.arange(first, first + n, dtype=torch.int32)
                table[i, :n] = pages
                maps.append((pages[:, None] * H + torch.arange(H)).tolist())
                first += n
            batch = HeadPageBatch(cache, table, True, H, lengths, counts)
        else:
            for req, n in zip(ids, blocks):
                pool.reserve(req, n)
            layout = (
                "head_indexed"
                if mode.endswith("_indexed")
                else "expanded"
                if mode == "fragmented"
                else "auto"
            )
            batch = HeadPageBatch.from_pool(
                cache, pool, ids, lengths, counts, layout=layout
            )
            maps = [list(zip(*pool.page_table(req).values())) for req in ids]
            assert batch.dense == (mode == "aligned")
        if device.type == "cuda":
            torch.cuda.synchronize()
        build_us = (perf_counter() - t) * 1e6
        for mapping, kv, c in zip(maps, histories, counts):
            p = torch.tensor(mapping, device=device)
            ix = torch.arange(len(kv) - c, device=device)
            cache[p[ix // B], (ix % B)[:, None]] = kv[:-c].to(device)

        write = partial(batch.write, k, v)
        forward = partial(batch.attention, q, fa)

        def full(write=write, forward=forward):
            write()
            return forward()

        o = full()
        torch.testing.assert_close(o.cpu().float(), reference, atol=0.008, rtol=0.02)
        for mapping, kv in zip(maps, histories):
            ix = torch.arange(len(kv), device=device)
            stored = cache[
                torch.tensor(mapping, device=device)[ix // B], (ix % B)[:, None]
            ]
            torch.testing.assert_close(stored.cpu(), kv, atol=0, rtol=0)
        result = dict(
            dense_kernel=batch.dense,
            head_indexed=batch.head_indexed,
            fa_rows=batch.cu.numel() - 1,
            reordered=batch.reorder,
            setup_us=build_us,
            live_request_pages=total * H,
            unused_head_pages=pool.free_pages if mode != "native" else total * H,
            free_aligned_groups=pool.contiguous_groups if mode != "native" else total,
            max_abs_error=(o.cpu().float() - reference).abs().max().item(),
        )
        if device.type == "cuda":
            for name, fn in [
                ("write", write),
                ("attention", forward),
                ("full", full),
            ]:
                result[name], graph, output = timer(fn, repeats)
                if name == "full":
                    # A replay must see the current contents of the input buffers.
                    q.neg_()
                    v.neg_()
                    graph.replay()
                    changed = [kv.clone() for kv in histories]
                    for kv, c in zip(changed, counts):
                        kv[-c:, :, D:].neg_()
                    torch.testing.assert_close(
                        output.cpu().float(),
                        expected(q.cpu(), changed, counts),
                        atol=0.008,
                        rtol=0.02,
                    )
                    q.neg_()
                    v.neg_()
                del graph, output
        results[mode] = result
    return dict(
        case=case,
        lengths=lengths,
        query_lengths=counts,
        input_sha256=digest.hexdigest(),
        fa_version=fa if device.type == "cuda" else None,
        layouts=results,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument(
        "--head-indexed",
        action="store_true",
        help="Also test rank-3 page tables (patched FA3 or FA4)",
    )
    ap.add_argument("--fa-version", type=int, choices=(2, 3, 4))
    ap.add_argument("--case", choices=[*CASES, "all"], default="all")
    ap.add_argument(
        "--decode-length",
        type=int,
        help="Override the long context in decode and mixed",
    )
    ap.add_argument("--seed", type=int, default=7251)
    ap.add_argument("--replays", type=int, default=31)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.replays < 1 or (args.decode_length is not None and args.decode_length < 1):
        ap.error("length and replays must be positive")
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    elif device.type != "cpu":
        ap.error("choose cpu (correctness only) or cuda")
    cases = CASES if args.case == "all" else {args.case: CASES[args.case]}
    records = []
    with torch.inference_mode():
        for name, specs in cases.items():
            if args.decode_length and name in ("mixed", "decode"):
                specs = [(args.decode_length, 1), *specs[1:]]
            records.append(
                run(
                    name,
                    specs,
                    device,
                    args.seed,
                    args.replays,
                    args.head_indexed,
                    args.fa_version,
                )
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            dict(
                device=str(device),
                gpu=torch.cuda.get_device_name(device)
                if device.type == "cuda"
                else None,
                torch=str(torch.__version__),
                seed=args.seed,
                results=records,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
