# SPDX-License-Identifier: Apache-2.0
"""Batch views for the rank-local single-head page prototype (BF16 GQA)."""

import torch


class HeadPageBatch:
    """Build an FA table and current-token write slots outside graph capture.

    dense=True takes [request, block] native group IDs. Otherwise table holds
    [request, kv_head, block] individual page IDs. Token input and output
    remain in the model's native request/token/query-head order.
    """

    @classmethod
    def from_pool(cls, cache, pool, requests, lengths, queries, *, layout="auto"):
        if len(requests) != len(lengths) or not lengths:
            raise ValueError("expected a nonempty batch of request IDs")
        if cache.size(0) != pool.num_pages:
            raise ValueError("physical cache and allocator must have the same capacity")
        block = cache.shape[1]
        blocks = [(n + block - 1) // block for n in lengths]
        maps = [pool.page_table(req) for req in requests]
        aligned = [pool.dense_blocks(req) for req in requests]
        if layout not in ("auto", "expanded", "head_indexed"):
            raise ValueError(f"unknown head page layout {layout!r}")
        dense = layout == "auto" and all(group is not None for group in aligned)
        head_indexed = layout == "head_indexed"
        shape = (len(requests),) if dense else (len(requests), pool.num_heads)
        table = torch.zeros((*shape, max(blocks)), dtype=torch.int32)
        for i, (mapping, needed) in enumerate(zip(maps, blocks)):
            if len(mapping) != pool.num_heads or len(mapping[0]) < needed:
                raise ValueError(
                    "batch requires all local KV heads through the context end"
                )
            if dense:
                table[i, :needed] = torch.tensor(aligned[i][:needed])
            else:
                for h, ids in mapping.items():
                    table[i, h, :needed] = torch.tensor(ids[:needed])
        return cls(
            cache,
            table,
            dense,
            pool.num_heads,
            lengths,
            queries,
            head_indexed=head_indexed,
        )

    def __init__(
        self, cache, table, dense, num_heads, lengths, queries, *, head_indexed=False
    ):
        if (
            len(lengths) != len(queries)
            or not lengths
            or any(not 0 < q <= n for q, n in zip(queries, lengths))
        ):
            raise ValueError("expected one positive query chunk per context")
        pages, block, width = cache.shape
        if num_heads < 1 or pages % num_heads or width % 2 or not cache.is_contiguous():
            raise ValueError(
                "cache must contain aligned groups of interleaved K/V pages"
            )
        self.heads = num_heads
        self.block = block
        self.dense = dense
        self.lengths = tuple(lengths)
        self.queries = tuple(queries)
        self.max_k, self.max_q = max(lengths), max(queries)
        if dense and head_indexed:
            raise ValueError(
                "head-indexed addressing requires single-head physical pages"
            )
        self.head_indexed = head_indexed
        self.expanded = not dense and not head_indexed
        self.reorder = self.expanded and self.max_q > 1
        device = cache.device
        prefix = (len(lengths),) if dense else (len(lengths), num_heads)
        if (
            table.device.type != "cpu"
            or tuple(table.shape[:-1]) != prefix
            or table.size(-1) < (self.max_k + block - 1) // block
        ):
            raise ValueError("expected a host page table covering every context")
        limit = pages // num_heads if dense else pages
        for row, length in zip(table, lengths):
            live = row[..., : (length + block - 1) // block]
            if (
                live.min().item() < (1 if dense else num_heads)
                or live.max().item() >= limit
            ):
                raise ValueError("invalid physical page ID in active context")
        fa_table = table.flatten(0, 1) if self.expanded else table
        self.table = fa_table.to(device, torch.int32)
        slots, order, cu, used = [], [], [0], []
        start = 0
        for row, (n, q) in enumerate(zip(lengths, queries)):
            positions = torch.arange(n - q, n)
            col, offset = positions // block, positions % block
            if dense:
                slot = table[row, col].long() * block + offset
            else:
                slot = table[row, :, col].T.long() * block + offset[:, None]
                if self.reorder:
                    order.append(
                        torch.arange(start, start + q * num_heads)
                        .view(q, num_heads)
                        .T.flatten()
                    )
                start += q * num_heads
            slots.append(slot.flatten())
            for _ in range(num_heads if self.expanded else 1):
                cu.append(cu[-1] + q)
                used.append(n)
        self.slots = torch.cat(slots).to(device)
        if self.reorder:
            indices = torch.cat(order)
            self.to_fa = indices.to(device)
            self.from_fa = torch.argsort(indices).to(device)
        self.cu = torch.tensor(cu, device=device, dtype=torch.int32)
        self.used = torch.tensor(used, device=device, dtype=torch.int32)
        self.scale_tensor = torch.ones((), device=device, dtype=torch.float32)
        view = (
            cache.view(-1, num_heads, block, width).transpose(1, 2)
            if dense
            else cache.unsqueeze(2)
        )
        self.k, self.v = view.chunk(2, dim=-1)

    def write(self, k, v):
        if not self.dense:
            k, v = k.reshape(-1, 1, k.size(-1)), v.reshape(-1, 1, v.size(-1))
        if k.is_cuda:
            from vllm import _custom_ops as ops

            ops.reshape_and_cache_flash(
                k,
                v,
                self.k,
                self.v,
                self.slots,
                "auto",
                self.scale_tensor,
                self.scale_tensor,
            )
        else:
            page, offset = self.slots // self.block, self.slots % self.block
            self.k[page, offset] = k
            self.v[page, offset] = v

    def attention(self, q, fa_version):
        original_shape = q.shape
        if self.head_indexed and q.is_cuda and fa_version != 3:
            raise ValueError("head-indexed GPU attention needs the patched Hopper FA3")
        if self.expanded:
            q = q.view(-1, q.size(1) // self.heads, q.size(-1))
            if self.reorder:
                q = q.index_select(0, self.to_fa)
        if q.is_cuda:
            from vllm.vllm_flash_attn.flash_attn_interface import flash_attn_varlen_func

            out = flash_attn_varlen_func(
                q,
                self.k,
                self.v,
                max_seqlen_q=self.max_q,
                cu_seqlens_q=self.cu,
                max_seqlen_k=self.max_k,
                seqused_k=self.used,
                block_table=self.table,
                causal=True,
                fa_version=fa_version,
            )
        else:
            out = self._cpu_attention(q)
        if self.reorder:
            out = out.index_select(0, self.from_fa)
        return out.reshape(original_shape)

    def _cpu_attention(self, q):
        """Exercise the same table, cu_seqlens and physical strides on CPU."""
        from torch.nn.functional import scaled_dot_product_attention

        outputs = []
        for i, n in enumerate(self.used.tolist()):
            a, b = self.cu[i : i + 2].tolist()
            blocks = (n + self.block - 1) // self.block
            if self.head_indexed:
                ids = self.table[i, :, :blocks].long()
                k, v = [
                    x[ids, :, 0, :].flatten(1, 2)[:, :n].float()
                    for x in (self.k, self.v)
                ]
            else:
                ids = self.table[i, :blocks].long()
                k, v = [
                    x[ids].flatten(0, 1)[:n].transpose(0, 1).float()
                    for x in (self.k, self.v)
                ]
            mask = torch.arange(n)[None, :] <= torch.arange(n - (b - a), n)[:, None]
            outputs.append(
                scaled_dot_product_attention(
                    q[a:b].transpose(0, 1).float(),
                    k,
                    v,
                    attn_mask=mask,
                    enable_gqa=True,
                ).transpose(0, 1)
            )
        return torch.cat(outputs).to(q.dtype)
