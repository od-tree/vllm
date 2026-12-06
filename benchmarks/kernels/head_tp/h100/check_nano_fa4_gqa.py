# SPDX-License-Identifier: Apache-2.0
"""Validate the NanoCP FA4 adapter and SP merge on one Blackwell GPU."""

import argparse
import json
from pathlib import Path

import torch
from nanodeploy.kernels.attention import inter_rank_gqa_fwd_batch_decode_combine_kv
from nanodeploy.kernels.gqa_attention import FlashAttention4GQA


def reference(q, k, v, *, causal):
    q_len, heads, dim = q.shape
    k_len, kv_heads, _ = k.shape
    if not k_len:
        return torch.zeros_like(q, dtype=torch.float32), q.new_full(
            (q_len, heads), float("-inf"), dtype=torch.float32
        )
    grouped_q = q.float().view(q_len, kv_heads, heads // kv_heads, dim)
    logits = torch.einsum("qhgd,khd->qhgk", grouped_q, k.float()) * dim**-0.5
    if causal:
        pos_q = torch.arange(k_len - q_len, k_len, device=q.device)
        pos_k = torch.arange(k_len, device=q.device)
        logits.masked_fill_(pos_k > pos_q[:, None, None, None], float("-inf"))
    output = torch.einsum("qhgk,khd->qhgd", logits.softmax(-1), v.float())
    return output.reshape_as(q), logits.logsumexp(-1).reshape(q_len, heads)


def offsets(lengths):
    ends = torch.tensor([0, *lengths], dtype=torch.int32).cumsum(0)
    return ends.to(device="cuda", dtype=torch.int32)


def error(actual, expected):
    torch.testing.assert_close(actual.float(), expected, atol=0.009, rtol=0.025)
    return (actual.float() - expected).abs().max().item()


def allocate_paged_cache(rows, block_size, blocks_per_row, kv_heads, dim):
    pages = rows * blocks_per_row
    kv_shape = (pages, block_size, kv_heads, dim)
    k, v = (
        torch.randn(kv_shape, device="cuda", dtype=torch.bfloat16) for _ in range(2)
    )
    ids = torch.randperm(pages, device="cuda", dtype=torch.int32)
    return k, v, ids.view(rows, blocks_per_row)


def read_paged(cache, pages, length):
    block_size = cache.shape[1]
    count = (length + block_size - 1) // block_size
    return cache[pages[:count].long()].flatten(0, 1)[:length]


def check_prefill(backend, kv_heads, dim):
    heads = kv_heads * 8
    block_size = 256
    lengths = [272, 521, 18]
    queries = [21, 47, 18]
    k_cache, v_cache, table = allocate_paged_cache(
        len(lengths), block_size, 4, kv_heads, dim
    )
    q = torch.randn(sum(queries), heads, dim, device="cuda", dtype=torch.bfloat16)
    ks = [read_paged(k_cache, page, n) for page, n in zip(table, lengths, strict=True)]
    vs = [read_paged(v_cache, page, n) for page, n in zip(table, lengths, strict=True)]
    expected = torch.cat([
        reference(q_row, k, v, causal=True)[0]
        for q_row, k, v in zip(q.split(queries), ks, vs, strict=True)
    ])
    arguments = dict(
        cu_q=offsets(queries), cu_k=offsets(lengths), max_q=max(queries),
        max_k=max(lengths), scale=dim**-0.5,
    )
    dense = backend.prefill(q, torch.cat(ks), torch.cat(vs), page_table=None, **arguments)
    paged = backend.prefill(q, k_cache, v_cache, page_table=table, **arguments)
    return {"dense_varlen": error(dense, expected), "paged_prefix": error(paged, expected)}


def check_decode_graph(backend, kv_heads, dim):
    heads = kv_heads * 8
    block_size = 256
    sp_size, batch = 2, 4
    lengths = [[4103, 0, 0, 57], [879, 133, 0, 0]]
    q = torch.randn(batch, 1, heads, dim, device="cuda", dtype=torch.bfloat16)
    shards = [allocate_paged_cache(batch, block_size, 18, kv_heads, dim)
              for _ in range(sp_size)]
    tables = [torch.nn.functional.pad(table, (0, 128 - table.shape[-1]), value=-1)
              for _, _, table in shards]
    lens = torch.tensor(lengths, device="cuda", dtype=torch.int32)

    def decode():
        rank_outputs, rank_lse = zip(*[
            backend.decode(q, k, v, lengths=lens[rank], page_table=tables[rank],
                           scale=dim**-0.5)
            for rank, (k, v, _) in enumerate(shards)
        ])
        merged = inter_rank_gqa_fwd_batch_decode_combine_kv(
            torch.stack(rank_outputs).squeeze(2), torch.stack(rank_lse), lens,
            heads, dim, batch, sp_size,
        )
        return rank_outputs, rank_lse, merged

    # Warm JIT and allocation separately from capture.
    decode()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        rank_outputs, rank_lse, merged = decode()

    def check():
        expected_outputs = []
        max_lse_error = 0.0
        for row, q_row in enumerate(q):
            keys, vals = [], []
            for rank, (k_cache, v_cache, _) in enumerate(shards):
                n = int(lens[rank, row].item())
                k = read_paged(k_cache, tables[rank][row], n)
                v = read_paged(v_cache, tables[rank][row], n)
                expected, expected_lse = reference(q_row, k, v, causal=False)
                error(rank_outputs[rank][row], expected)
                assert tuple(rank_lse[rank].shape) == (batch, heads, 1)
                assert rank_lse[rank].dtype == torch.float32
                actual_lse = rank_lse[rank][row, :, 0]
                torch.testing.assert_close(actual_lse, expected_lse[0], atol=0.002, rtol=0.002)
                if n:
                    max_lse_error = max(
                        max_lse_error, (actual_lse - expected_lse[0]).abs().max().item()
                    )
                keys.append(k)
                vals.append(v)
            # The true answer is one attention over the concatenated KV,
            # calculated independently from the merge.
            expected_outputs.append(
                reference(q_row, torch.cat(keys), torch.cat(vals), causal=False)[0]
            )
        return {"merged_output": error(merged, torch.cat(expected_outputs)),
                "partial_lse": max_lse_error}

    graph.replay()
    initial = check()
    q.mul_(-0.75)
    for table in tables:
        table[:, :18].copy_(table[:, :18].roll(1, dims=-1))
    lens.copy_(torch.tensor(
        [[4111, 256, 0, 0], [863, 0, 0, 128]], device="cuda", dtype=torch.int32
    ))
    graph.replay()
    return {"initial": initial, "after_changed_pages_and_lengths": check()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=Path("nano-fa4-check.json"), type=Path)
    args = parser.parse_args()
    assert torch.cuda.get_device_capability() == (10, 3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(1121)
    backend = FlashAttention4GQA()
    results = []
    with torch.inference_mode():
        for kv_heads, dim in ((4, 128), (2, 256)):
            print(f"Testing D{dim}, {kv_heads} KV heads", flush=True)
            result = dict(kv_heads=kv_heads, head_dim=dim)
            result["prefill_max_abs"] = check_prefill(backend, kv_heads, dim)
            result["decode_graph_max_abs"] = check_decode_graph(backend, kv_heads, dim)
            results.append(result)
            print(json.dumps(result), flush=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
