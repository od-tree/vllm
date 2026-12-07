# SPDX-License-Identifier: Apache-2.0
"""Batch independent packed leases into the same pair of per-layer exchanges."""

from dataclasses import dataclass
from numbers import Integral

import torch

from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1 import head_tp_profile as profile
from vllm.v1.worker.gpu.head_tp_decode import HeadTPDecode
from vllm.v1.worker.gpu.head_tp_group import shard_block_table


@dataclass
class RequestShard:
    request_id: str
    members: tuple[int, ...]
    heads: tuple[int, ...]
    table: torch.Tensor | None  # only materialized on members


def uniform_row_offsets(shards, world, stride):
    """Fixed per-request stride on each member, even for different TP widths."""
    occupied = [0] * world
    offsets = {}
    for slot, shard in shards:
        for rank in shard.members:
            offsets[slot, rank] = occupied[rank] * stride
            occupied[rank] += 1
    return offsets


def variable_row_offsets(shards, world):
    """Prefix-sum the actual head counts independently on each member."""
    end = [0] * world
    offsets = {}
    for slot, shard in shards:
        for rank, heads in zip(shard.members, shard.heads, strict=True):
            offsets[slot, rank] = end[rank]
            end[rank] += heads
    return offsets


class BatchedHeadTPDecode(HeadTPDecode):
    fixed_pair = False

    def __init__(self, *args, per_request_heads, slot_limit, **kwargs):
        super().__init__(*args, shard_slots=per_request_heads * slot_limit, **kwargs)
        self.world = torch.distributed.get_world_size(self.group)
        self.slot_limit = slot_limit
        self.shards: dict[int, RequestShard] = {}
        self.send_rows = self.row.new_zeros(slot_limit)
        self.source_heads = self.row.new_zeros(self.shard_slots)
        self.output_heads = self.row.new_zeros(len(self.local_mask), self.h)
        self.live_heads = self.local_mask.new_zeros(self.shard_slots)
        self.write_offsets = self.offset.new_zeros(self.shard_slots)
        self.no_owner = torch.zeros_like(self.has_owner)

    def change_layout(
        self, action, owner, req_id, packed, dense, position, members, head_counts, slot
    ):
        if position or dense or slot // self.slot_limit != owner:
            raise ValueError("invalid batch layout transition")
        self._mapping_key = None
        if self.asymmetric_backend is not None:
            self.asymmetric_backend._mapping_key = None
        if action == "drop":
            if self.shards[slot].request_id != req_id:
                raise RuntimeError("stale Head-TP slot release")
            del self.shards[slot]
            return
        if action != "pack" or slot in self.shards or members[0] != owner:
            raise RuntimeError("conflicting Head-TP slot allocation")
        heads = tuple(head_counts) or (self.h // len(members),) * len(members)
        if sum(heads) != self.h or len(heads) != len(members) or min(heads) < 1:
            raise ValueError("invalid head partition")
        table = None
        if self.rank in members:
            physical = torch.tensor(packed, device=self.device, dtype=torch.int32)
            table = shard_block_table(
                physical, self.head_ids, heads[members.index(self.rank)]
            )
        self.shards[slot] = RequestShard(req_id, tuple(members), heads, table)

    def stage(
        self, rows, seq_lens, b, table, *, counts, mixed, routes, table_revision=None
    ):
        self.step += 1
        active = [(slot, self.shards[slot]) for slot, (_, n) in enumerate(routes) if n]
        by_id = {row.req_id: i for i, row in enumerate(rows)}
        owned = {}
        for slot, shard in active:
            if shard.members[0] == self.rank:
                i = by_id[shard.request_id]
                if (rows[i].position, counts[i]) != routes[slot]:
                    raise RuntimeError("batch row differs from its packed route")
                owned[slot] = i
        self.mixed = mixed
        if mixed:
            self._mapping_key = None
            starts = [0]
            for n in counts:
                starts.append(starts[-1] + n)
            self.write_mask = self.local_mask.new_zeros(b)
            for i in owned.values():
                self.write_mask[starts[i] : starts[i + 1]] = True
            self.mixed_args = rows, starts, table, owned, active, routes
            return
        self.write_mask = self.local_mask
        dense = b * self.h
        total = dense + self.shard_slots
        key = (
            table_revision,
            b,
            tuple((r.req_id, r.position // self.block) for r in rows),
            tuple((slot, routes[slot][0] // self.block) for slot, _ in active),
        )
        if self._mapping_key != key or table_revision is None:
            offsets = self.row_offsets(active)
            self.offsets = offsets
            self.table[:total].zero_()
            self.live_heads.zero_()
            self.local_mask.zero_()
            send = [0] * self.slot_limit
            gather = [[0] * self.h for _ in range(b)]
            if rows:
                m = self.table[:dense].view(b, self.h, self.columns)
                cols = min(table.shape[1], self.columns)
                m[: len(rows), :, :cols].copy_(
                    table[: len(rows), None, :cols] * self.h
                    + self.head_ids[None, :, None]
                )
            for slot, shard in active:
                if slot in owned:
                    i = owned[slot]
                    send[slot % self.slot_limit] = i
                    self.local_mask[i] = True
                    gather[i] = [
                        rank * self.shard_slots + offsets[slot, rank] + h
                        for rank, n in zip(shard.members, shard.heads, strict=True)
                        for h in range(n)
                    ]
                if shard.table is None:
                    continue
                ordinal = shard.members.index(self.rank)
                n = shard.heads[ordinal]
                first = sum(shard.heads[:ordinal])
                start = offsets[slot, self.rank]
                page = routes[slot][0] // self.block
                self.table[dense + start : dense + start + n, : page + 1].copy_(
                    shard.table[: page + 1].T
                )
                self.remote_pages[start : start + n].copy_(shard.table[page])
                self.source_heads[start : start + n].copy_(
                    slot * self.h + first + self.head_ids[:n]
                )
                self.live_heads[start : start + n].fill_(True)
            async_tensor_h2d(send, out=self.send_rows)
            async_tensor_h2d(gather, out=self.output_heads[:b])
            self._mapping_key = key
            self.update_kernel_table(b)
        self.used[:total].zero_()
        dense_used = self.used[:dense].view(b, self.h)
        if rows:
            dense_used[: len(rows)].copy_(seq_lens[: len(rows), None])
        for i in owned.values():
            dense_used[i].zero_()
        packed_rows = set(owned.values())
        spans = [
            (i * self.h, self.h, r.position + 1)
            for i, r in enumerate(rows)
            if i not in packed_rows
        ]
        dense_spans = len(spans)
        for slot, shard in active:
            if shard.table is None:
                continue
            pos, count = routes[slot]
            if count != 1:
                raise RuntimeError("a decode graph received a multi-token shard")
            n = shard.heads[shard.members.index(self.rank)]
            start = self.offsets[slot, self.rank]
            self.write_offsets[start : start + n].fill_(pos % self.block)
            self.used[dense + start : dense + start + n].fill_(pos + 1)
            spans.append((dense + start, n, pos + 1))
        if profile.KV_DIRECTORY:
            self.kv_work = (
                sum(heads * length for _, heads, length in spans[:dense_spans]),
                sum(heads * length for _, heads, length in spans[dense_spans:]),
                len(active),
            )
        if self.plan_splits:
            splits = [1] * total
            if spans:
                plan = self.policy.splits(
                    [length for _, _, length in spans],
                    [n for _, n, _ in spans],
                    block_n=self.split_block_n,
                    sms=self.sms,
                    limit=self.limit,
                    rank=self.rank,
                    step=self.step,
                )
                for (start, n, _), count in zip(spans, plan, strict=True):
                    if not isinstance(count, Integral) or not 1 <= count <= self.limit:
                        raise ValueError("invalid packed batch split count")
                    splits[start : start + n] = [count] * n
            async_tensor_h2d(splits, out=self.splits[:total])
        self.prepare_decode_metadata(b)

    def write_decode_kv(self, k, v, cache, slots):
        from vllm.v1.worker.gpu.head_tp_kernels import write_kv

        if slots.numel():
            write_kv(
                k,
                v,
                cache,
                slots.masked_fill(self.local_mask[: slots.numel()], -1),
                self,
                has_owner=self.no_owner,
            )

    def forward(self, q, k, v, cache, output, scale, *, local_kv_written=False):
        if self.mixed:
            return self.mixed_forward(q, k, v, cache, output[: len(q)], scale)
        from vllm.v1.worker.gpu.head_tp_kernels import receive

        b, h, g, d = len(q), self.h, self.q_per_k, self.d
        grouped = q.reshape(b, h, g, d)
        packet = torch.cat(
            (
                grouped.index_select(0, self.send_rows),
                k.index_select(0, self.send_rows).unsqueeze(2),
                v.index_select(0, self.send_rows).unsqueeze(2),
            ),
            dim=2,
        )
        remote = (
            self._gather(packet)
            .reshape(-1, g + 2, d)
            .index_select(0, self.source_heads)
        )
        queries = self.query_workspace[: b * h + self.shard_slots]
        queries[: b * h].copy_(grouped.reshape(-1, g, d))
        receive(
            remote,
            queries[b * h :],
            cache,
            self,
            live_heads=self.live_heads,
            offsets=self.write_offsets,
        )
        key, value = cache.view(-1, self.block, 1, 2 * d).split(d, dim=-1)
        out = self.paged_decode(queries, key, value, scale)
        gathered = self._gather(out[b * h :]).index_select(
            0, self.output_heads[:b].flatten()
        )
        output[:b].copy_(
            torch.where(
                self.local_mask[:b, None, None],
                gathered.view(b, h * g, d),
                out[: b * h].view(b, h * g, d),
            )
        )
        return output[:b]

    def mixed_forward(self, q, k, v, cache, output, scale):
        rows, starts, table, owned, active, routes = self.mixed_args
        h, g, d = self.h, self.q_per_k, self.d
        grouped = q.reshape(-1, h, g, d)
        queries_per_owner = [0] * self.world
        partial_rows = [0] * self.world
        sends, returns = {}, {}
        for slot, shard in active:
            owner = shard.members[0]
            _, n = routes[slot]
            sends[slot] = queries_per_owner[owner]
            queries_per_owner[owner] += n
            for rank, heads in zip(shard.members, shard.heads, strict=True):
                returns[slot, rank] = partial_rows[rank]
                partial_rows[rank] += n * heads
        width = max(queries_per_owner)
        packet = q.new_zeros(width, h, g + 2, d)
        for slot, i in owned.items():
            sl = slice(starts[i], starts[i + 1])
            dst = packet[sends[slot] : sends[slot] + starts[i + 1] - starts[i]]
            dst[:, :, :g], dst[:, :, g], dst[:, :, g + 1] = grouped[sl], k[sl], v[sl]
        gathered = self._gather(packet).view(self.world, width, h, g + 2, d)
        size = max(partial_rows)
        partial = q.new_zeros(size, g, d)
        for slot, shard in active:
            if shard.table is None:
                continue
            pos, n = routes[slot]
            j = shard.members.index(self.rank)
            begin, heads = sum(shard.heads[:j]), shard.heads[j]
            src = gathered[
                shard.members[0], sends[slot] : sends[slot] + n, begin : begin + heads
            ]
            o = self.attend_chunk(
                cache,
                scale,
                src[:, :, :g],
                shard.table,
                pos,
                src[:, :, g:].reshape(n, heads, 2 * d),
            )
            start = returns[slot, self.rank]
            partial[start : start + n * heads].copy_(o.reshape(-1, g, d))
        received = self._gather(partial).view(self.world, size, g, d)
        dest = output.view(-1, h, g, d)
        dest.zero_()
        for i, row in enumerate(rows):
            if i not in owned.values():
                sl = slice(starts[i], starts[i + 1])
                dest[sl] = self.attend_chunk(
                    cache,
                    scale,
                    grouped[sl],
                    table[i, :, None] * h + self.head_ids,
                    row.position,
                )
        for slot, i in owned.items():
            shard = self.shards[slot]
            n = routes[slot][1]
            first = 0
            for rank, heads in zip(shard.members, shard.heads, strict=True):
                start = returns[slot, rank]
                dest[starts[i] : starts[i + 1], first : first + heads] = received[
                    rank, start : start + n * heads
                ].view(n, heads, g, d)
                first += heads
        return output


class UniformBatchDecode(BatchedHeadTPDecode):
    """Even partitions: fixed-stride request slots and a smaller capture."""

    def needs_asymmetric_graph(self, routes):
        return any(
            n and len(set(self.shards[i].heads)) > 1 for i, (_, n) in enumerate(routes)
        )

    def row_offsets(self, active):
        return uniform_row_offsets(active, self.world, self.h // 2)


class VariableBatchDecode(BatchedHeadTPDecode):
    """Mixed partitions: pack each rank's variable-length head slices."""

    def row_offsets(self, active):
        return variable_row_offsets(active, self.world)
