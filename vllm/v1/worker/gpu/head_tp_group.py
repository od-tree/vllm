# SPDX-License-Identifier: Apache-2.0
"""Request-scoped GQA shards on a shared DP collective schedule."""

from math import gcd

import torch
import torch.distributed as dist

from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.worker.gpu.head_tp_decode import HeadTPDecode


def shard_block_table(physical, head_ids, heads):
    """Map (logical block, local head) to single-head slots in whole pages."""
    total = head_ids.numel()
    slots = (physical[:, None] * total + head_ids).flatten()
    blocks = slots.numel() // heads
    # A full tile fits exactly into whole physical pages. Keep consecutive
    # token blocks of each head adjacent, including on the smaller final tile.
    span = total // gcd(heads, total)
    full, tail = divmod(blocks, span)
    end = full * heads * span
    table = slots[:end].reshape(full, heads, span).transpose(1, 2).reshape(-1, heads)
    if tail:
        last = slots[end : end + tail * heads].view(heads, tail).T
        table = torch.cat((table, last))
    return table


class GroupHeadTPDecode(HeadTPDecode):
    """Each rank can serve dense rows and one resident request's head shard."""

    fixed_pair = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.world = dist.get_world_size(self.group)
        self.members = ()
        self.head_counts = ()
        self.request_id = None
        self.shard_table = None
        self.source_heads = torch.zeros(
            self.shard_slots, dtype=torch.long, device=self.device
        )
        self.output_heads = torch.zeros(self.h, dtype=torch.long, device=self.device)
        self.live_heads = torch.zeros(
            self.shard_slots, dtype=torch.bool, device=self.device
        )
        self.no_owner = torch.zeros_like(self.has_owner)

    def change_layout(
        self, action, owner, req_id, packed, dense, position, members=(), head_counts=()
    ):
        if position or dense or action not in ("pack", "drop"):
            raise ValueError(
                "multi-rank packed leases must be established before prefill"
            )
        if action == "drop":
            if self.request_id != req_id or self.members != tuple(members):
                raise RuntimeError("cannot retire a different Head-TP lease")
            self.members, self.head_counts, self.request_id, self.shard_table = (
                (),
                (),
                None,
                None,
            )
        else:
            if self.members or owner != members[0] or self.rank not in members:
                raise RuntimeError("conflicting Head-TP group membership")
            width = len(members)
            counts = tuple(head_counts) or (self.h // width,) * width
            if (
                len(counts) != width
                or sum(counts) != self.h
                or min(counts) < 1
                or max(counts) > self.shard_slots
            ):
                raise ValueError("invalid head counts for captured shard capacity")
            self.members, self.head_counts, self.request_id = (
                tuple(members),
                counts,
                req_id,
            )
            heads = counts[self.members.index(self.rank)]
            physical = torch.tensor(packed, device=self.device, dtype=torch.int32)
            self.shard_table = shard_block_table(physical, self.head_ids, heads)
        self._mapping_key = None

    def stage(
        self, rows, seq_lens, b, table, *, counts, mixed, routes, table_revision=None
    ):
        self.step += 1
        owner = self.members[0] if self.members else None
        pos, n = routes[owner] if owner is not None else (-1, 0)
        idx = next(
            (
                i
                for i, r in enumerate(rows)
                if owner == self.rank and r.req_id == self.request_id
            ),
            None,
        )
        if (idx is not None) != (owner == self.rank and n > 0):
            raise RuntimeError("packed owner batch and DP route disagree")
        if idx is not None and (counts[idx], rows[idx].position) != (n, pos):
            raise RuntimeError(
                "packed token count or position disagrees with scheduler"
            )
        ordinal = self.members.index(self.rank) if self.members else 0
        heads = self.head_counts[ordinal] if self.members else 0
        begin = sum(self.head_counts[:ordinal])
        self.mixed = mixed
        if mixed:
            self._mapping_key = None
            self.write_mask = torch.zeros(b, dtype=torch.bool, device=self.device)
            if idx is not None:
                start = sum(counts[:idx])
                self.write_mask[start : start + n] = True
            self.mixed_args = (
                rows,
                counts,
                table,
                idx,
                pos,
                n,
                begin,
                heads,
                max(num for _, num in routes),
            )
            return
        if n > 1:
            raise ValueError("uniform packed decode expects one token per request")
        self.write_mask = self.local_mask
        dense_rows = b * self.h
        key = (
            table_revision,
            b,
            tuple((r.req_id, r.position // self.block) for r in rows),
            idx,
            pos // self.block if n else -1,
            self.members,
        )
        if table_revision is None or self._mapping_key != key:
            self.table[: dense_rows + self.shard_slots].zero_()
            self.local_mask.zero_()
            self.row.fill_(idx if idx is not None else 0)
            if rows:
                mapping = self.table[:dense_rows].view(b, self.h, self.columns)
                cols = min(table.shape[1], self.columns)
                mapping[: len(rows), :, :cols].copy_(
                    table[: len(rows), None, :cols] * self.h
                    + self.head_ids[None, :, None]
                )
            if idx is not None:
                self.local_mask[idx] = True
                gather_ids = [
                    r * self.shard_slots + j
                    for r, count in zip(self.members, self.head_counts, strict=True)
                    for j in range(count)
                ]
                async_tensor_h2d(gather_ids, out=self.output_heads)
            self.live_heads.zero_()
            if n:
                page = pos // self.block
                self.table[dense_rows : dense_rows + heads, : page + 1].copy_(
                    self.shard_table[: page + 1].T
                )
                self.remote_pages[:heads].copy_(self.shard_table[page])
                self.source_heads[:heads].copy_(
                    owner * self.h + begin + self.head_ids[:heads]
                )
                self.live_heads[:heads].fill_(True)
            self._mapping_key = key
            self.update_kernel_table(b)
        used = self.used[:dense_rows].view(b, self.h)
        used.zero_()
        if rows:
            used[: len(rows)].copy_(seq_lens[: len(rows), None])
        if idx is not None:
            used[idx].zero_()
        self.used[dense_rows : dense_rows + self.shard_slots].zero_()
        if n:
            self.offset.fill_(pos % self.block)
            self.used[dense_rows : dense_rows + heads].fill_(pos + 1)

        if self.plan_splits:
            lengths = [r.position + 1 for r in rows] + [max(pos + 1, 1)]
            active = [self.h if i != idx else 0 for i in range(len(rows))] + [
                heads if n else 0
            ]
            # Inactive physical rows have zero KV length and need one split.
            live = [i for i, h in enumerate(active) if h]
            plan = (
                self.policy.splits(
                    [lengths[i] for i in live],
                    [active[i] for i in live],
                    block_n=self.split_block_n,
                    sms=self.sms,
                    limit=self.limit,
                    rank=self.rank,
                    step=self.step,
                )
                if live
                else []
            )
            splits = [1] * (dense_rows + self.shard_slots)
            for i, count in zip(live, plan, strict=True):
                if not 1 <= count <= self.limit:
                    raise ValueError("invalid Head-TP split count")
                start = dense_rows if i == len(rows) else i * self.h
                splits[start : start + active[i]] = [count] * active[i]
            async_tensor_h2d(splits, out=self.splits[: len(splits)])
        self.prepare_decode_metadata(b, return_row=idx)

    def write_decode_kv(self, k, v, cache, slots):
        from vllm.v1.worker.gpu.head_tp_kernels import write_kv

        if slots.numel():
            slots = slots.masked_fill(self.local_mask[: slots.numel()], -1)
            write_kv(k, v, cache, slots, self, has_owner=self.no_owner)

    def forward(self, q, k, v, cache, output, scale, *, local_kv_written=False):
        if self.mixed:
            return self.mixed_forward(q, k, v, cache, output[: q.shape[0]], scale)
        from vllm.v1.worker.gpu.head_tp_kernels import receive

        b, h, g, d = q.shape[0], self.h, self.q_per_k, self.d
        grouped = q.reshape(b, h, g, d)
        packet = torch.cat(
            (
                grouped.index_select(0, self.row),
                k.index_select(0, self.row).unsqueeze(2),
                v.index_select(0, self.row).unsqueeze(2),
            ),
            dim=2,
        ).squeeze(0)
        remote = self._gather(packet).index_select(0, self.source_heads)
        queries = self.query_workspace[: b * h + self.shard_slots]
        queries[: b * h].copy_(grouped.reshape(b * h, g, d))
        receive(remote, queries[b * h :], cache, self, live_heads=self.live_heads)
        key, value = cache.view(-1, self.block, 1, 2 * d).split(d, dim=-1)
        direct = (
            output.shape == (b + 1, h * g, d)
            and output.dtype == q.dtype
            and output.is_contiguous()
        )
        storage = output if direct else q.new_empty((b + 1, h * g, d))
        out = storage.view(-1, g, d)
        self.paged_decode(
            queries, key, value, scale, out=out[: b * h + self.shard_slots]
        )
        returned = self._gather(out[b * h : b * h + self.shard_slots]).index_select(
            0, self.output_heads
        )
        storage.index_copy_(0, self.return_row, returned.view(1, h * g, d))
        if storage is not output:
            output[:b].copy_(storage[:b])
        return output[:b]

    def mixed_forward(self, q, k, v, cache, output, scale):
        rows, counts, table, idx, pos, n, begin, heads, width = self.mixed_args
        h, g, d = self.h, self.q_per_k, self.d
        grouped = q.reshape(-1, h, g, d)
        packet = q.new_zeros(width, h, g + 2, d)
        if idx is not None:
            start = sum(counts[:idx])
            sl = slice(start, start + n)
            packet[:n, :, :g] = grouped[sl]
            packet[:n, :, g] = k[sl]
            packet[:n, :, g + 1] = v[sl]
        packets = self._gather(packet).view(self.world, width, h, g + 2, d)
        partial = q.new_zeros(width, self.shard_slots, g, d)
        if n:
            shard = packets[self.members[0], :n, begin : begin + heads]
            partial[:n, :heads] = self.attend_chunk(
                cache,
                scale,
                shard[:, :, :g],
                self.shard_table,
                pos,
                shard[:, :, g:].reshape(n, heads, 2 * d),
            )
        dest = output.view(-1, h, g, d)
        dest.zero_()
        start = 0
        for i, (row, count) in enumerate(zip(rows, counts)):
            sl = slice(start, start + count)
            if i != idx:
                addr = table[i, :, None] * h + self.head_ids
                dest[sl] = self.attend_chunk(
                    cache, scale, grouped[sl], addr, row.position
                )
            start += count
        gathered = self._gather(partial).view(self.world, width, self.shard_slots, g, d)
        if idx is not None:
            start = sum(counts[:idx])
            first = 0
            for rank, count in zip(self.members, self.head_counts, strict=True):
                dest[start : start + n, first : first + count] = gathered[
                    rank, :n, :count
                ]
                first += count
        return output
