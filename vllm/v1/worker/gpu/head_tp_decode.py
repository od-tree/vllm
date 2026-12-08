# SPDX-License-Identifier: Apache-2.0
"""Two-worker head-sharded GQA for single-token Qwen3 MoE decode.

Cooperating ranks each store only their local KV heads in regular pool pages.
Virtual FA rows address one head each, including ordinary local requests.
"""

import weakref
from numbers import Integral

import torch
import torch.distributed as dist

from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1 import head_tp_profile as profile
from vllm.v1.attention.backends.fa_utils import FA4_HD256_PAGE_SIZE
from vllm.v1.attention.backends.fa4_paged_kv import expand_head_pages
from vllm.v1.decode_tiles import packed_flash_layout
from vllm.v1.head_tp import DecodePolicy as DecodePolicy
from vllm.v1.head_tp import DecodeRow as DecodeRow
from vllm.v1.head_tp_config import HeadTPConfig

logger = init_logger(__name__)


class HeadTPDecode:
    fixed_pair = True
    slot_limit = 1
    asymmetric_backend = None
    _using_asymmetric = False

    def backend_for(self, asymmetric):
        if self.asymmetric_backend is None:
            return self
        backend = self.asymmetric_backend if asymmetric else self
        if self._using_asymmetric != asymmetric:
            for ref in self._bindings:
                if (target := ref()) is not None:
                    target.head_tp_decode = backend
            self._using_asymmetric = asymmetric
        return backend

    def needs_asymmetric_graph(self, routes):
        return self.asymmetric_backend.request_id is not None

    @classmethod
    def from_runner(cls, runner, options: HeadTPConfig):
        from vllm.distributed.parallel_state import get_dp_group
        from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl
        from vllm.v1.head_tp import make_decode_policy, packed_attention_group

        config = runner.vllm_config
        text = config.model_config.hf_text_config
        parallel = config.parallel_config
        if (
            text.model_type not in ("qwen3_moe", "qwen3_5_moe_text")
            or runner.dp_size < 2
            or parallel.tensor_parallel_size != 1
            or parallel.pipeline_parallel_size != 1
            or runner.speculator is not None
            or runner.ubatch_runner is not None
            or runner.dcp_size != 1
            or runner.pcp_manager is not None
        ):
            raise ValueError(
                "head_tp requires multiple DP workers, Qwen3 or Qwen3.5 MoE, "
                "single-token decode, TP=PP=1 and no microbatching"
            )
        group_id = packed_attention_group(runner.kv_cache_config)
        groups = runner.attn_groups[group_id]
        layers = [
            runner.compilation_config.static_forward_context[name]
            for group in groups
            for name in group.layer_names
        ]
        if not layers or any(
            not isinstance(layer.impl, FlashAttentionImpl) for layer in layers
        ):
            raise ValueError("head_tp requires the FLASH_ATTN backend")
        fa_versions = {layer.impl.vllm_flash_attn_version for layer in layers}
        if len(fa_versions) != 1 or None in fa_versions:
            raise ValueError("head_tp requires the same FA version across packed layers")
        fa_options = {"fa_version": fa_versions.pop()}
        policy = make_decode_policy(options)
        dp = get_dp_group()
        from vllm.v1.head_tp_admission import (
            configured_head_splits,
            supported_tp_sizes,
        )
        from vllm.v1.worker.gpu.head_tp_group import GroupHeadTPDecode

        kv_heads = text.num_key_value_heads
        widths = supported_tp_sizes(runner.dp_size, kv_heads, options.tp_sizes)
        layouts = configured_head_splits(options, kv_heads, widths)
        slots = max([kv_heads // 2, *(max(layout) for layout in layouts)])
        args = (
            [layer.kv_cache for layer in layers],
            text.num_attention_heads,
            runner.max_model_len,
            runner.max_num_reqs,
            options.context_limit(runner.max_model_len),
            options.max_splits,
            policy,
            runner.dp_rank,
            dp.device_group,
            dp.cpu_group,
        )
        limit = options.max_packed_requests
        if limit > 1:
            from vllm.v1.worker.gpu.head_tp_batch import (
                UniformBatchDecode,
                VariableBatchDecode,
            )

            decode = UniformBatchDecode(
                *args, per_request_heads=kv_heads // 2, slot_limit=limit, **fa_options
            )
            if layouts:
                decode.asymmetric_backend = VariableBatchDecode(
                    *args, per_request_heads=slots, slot_limit=limit, **fa_options
                )
                decode.asymmetric_backend.shards = decode.shards
        elif runner.dp_size > 2:
            decode = GroupHeadTPDecode(*args, shard_slots=slots, **fa_options)
        else:
            decode = cls(*args, **fa_options)
            if layouts:
                decode.asymmetric_backend = GroupHeadTPDecode(
                    *args, shard_slots=slots, **fa_options
                )
        if decode.asymmetric_backend is not None:
            decode._bindings = tuple(
                weakref.ref(target)
                for target in (
                    *(group.get_metadata_builder(0) for group in groups),
                    *(layer.impl for layer in layers),
                )
            )
        decode.kv_group_id = group_id
        if decode.asymmetric_backend is not None:
            decode.asymmetric_backend.kv_group_id = group_id
        if decode.block != runner.block_tables.block_sizes[group_id]:
            raise ValueError(
                "head_tp requires the original allocator KV page view"
            )
        for group in groups:
            group.get_metadata_builder(0).head_tp_decode = decode
        for layer in layers:
            layer.impl.head_tp_decode = decode
        return decode

    def __init__(
        self,
        caches,
        q_heads,
        max_len,
        max_rows,
        capacity,
        split_limit,
        policy,
        rank,
        device_group,
        cpu_group,
        *,
        shard_slots=None,
        fa_version=None,
    ):
        self.caches = caches
        self.h, self.block, width = caches[0].shape[1:]
        self.d = width // 2
        self.half = self.h // 2
        self.shard_slots = self.half if shard_slots is None else shard_slots
        self.q_per_k = q_heads // self.h
        if (
            self.h < 2
            or (self.fixed_pair and self.h % 2)
            or q_heads % self.h
            or self.d not in (128, 256)
        ):
            raise ValueError(
                "Head-TP requires GQA, divisible KV heads and head_dim 128 or 256"
            )
        for cache in caches:
            if (
                cache.shape != caches[0].shape
                or not cache.is_contiguous()
                or cache.dtype != torch.bfloat16
            ):
                raise ValueError(
                    "head_tp needs BF16 contiguous KV; set VLLM_KV_CACHE_LAYOUT=LBHNC"
                )
        self.device = caches[0].device
        self.rank = rank
        self.max_len = max_len
        if capacity < 1:
            raise ValueError("head_tp.max_context must be positive")
        major = torch.cuda.get_device_capability(self.device)[0]
        if fa_version is None:
            from vllm.v1.attention.backends.fa_utils import get_flash_attn_version

            fa_version = get_flash_attn_version(
                head_size=self.d, head_size_v=self.d, supports_fa4_hd256=True
            )
        self.fa_version = fa_version
        fa4_page_size = None
        fa4_split_config = None
        if self.fa_version == 4 and major == 10:
            from vllm.vllm_flash_attn.flash_attn_interface import fa4_head_tp_splits

            if fa4_head_tp_splits():
                from vllm.vllm_flash_attn.cute.config import SWAPAB

                fa4_split_config = (
                    SWAPAB.tile_n, SWAPAB.page_multiple, SWAPAB.max_splits
                )
            elif self.d == 256:
                fa4_page_size = FA4_HD256_PAGE_SIZE
        flash = packed_flash_layout(
            self.fa_version,
            self.d,
            self.block,
            split_limit,
            fa4_page_size=fa4_page_size,
            fa4_split_config=fa4_split_config,
        )
        self.kernel_page_size = flash.page_size
        self.split_block_n = flash.tile_tokens
        self.limit = flash.split_limit
        self.fa4_explicit_splits = flash.fa4_explicit_splits
        self.plan_splits = flash.plan_splits
        self.policy = policy
        self.sms = torch.cuda.get_device_properties(self.device).multi_processor_count
        self.enabled = False
        self.step = 0
        self.resident = [None, None]
        self.physical = [[], []]
        self.address = [None, None]
        self.mixed = False
        self.kv_work = profile.KVWork(0, 0, 0)
        self.group = device_group
        self.cpu_group = cpu_group
        self._mapping_key = None
        self.columns = cdiv(self.max_len, self.block)
        rows = max_rows * self.h + self.shard_slots
        # One worker stream consumes these buffers sequentially across layers.
        self.query_workspace = caches[0].new_empty(rows, self.q_per_k, self.d)
        self.send_packet = caches[0].new_empty(self.half, self.q_per_k + 2, self.d)
        self.empty_slots = torch.empty(0, dtype=torch.long, device=self.device)
        self.table = torch.zeros(
            rows, self.columns, dtype=torch.int32, device=self.device
        )
        ratio = self.block // self.kernel_page_size
        self.kernel_table = self.table
        self.kernel_page_offsets = None
        if ratio > 1:
            self.kernel_page_offsets = torch.arange(
                ratio, dtype=torch.int32, device=self.device
            )
            self.kernel_table = self.table.new_zeros((rows, self.columns * ratio))
        self.used = torch.ones(rows, dtype=torch.int32, device=self.device)
        self.splits = torch.ones_like(self.used)
        # Non-causal GQA metadata: Q lengths, optional dynamic splits, and
        # one mutable tile counter. Graph buckets share this stable allocation.
        rounded = cdiv(rows, 4) * 4
        self.metadata_buffer = (
            self.used.new_empty(rounded * (1 + int(self.limit > 1)) + 1)
            if flash.fa3_scheduler_metadata
            else None
        )
        self.scheduler_metadata = None
        self.cu_q = torch.arange(rows + 1, dtype=torch.int32, device=self.device)
        self.row = torch.zeros(1, dtype=torch.long, device=self.device)
        self.return_row = self.row.clone()
        self.local_mask = torch.zeros(max_rows, dtype=torch.bool, device=self.device)
        self.remote_pages = torch.arange(
            self.shard_slots, dtype=torch.long, device=self.device
        )
        self.offset = torch.zeros(1, dtype=torch.long, device=self.device)
        self.owner_pages = self.remote_pages.clone()
        self.owner_offset = self.offset.clone()
        self.has_owner = torch.zeros(1, dtype=torch.bool, device=self.device)
        self.write_mask = self.local_mask
        self.incoming = torch.zeros(1, dtype=torch.bool, device=self.device)
        self.head_ids = torch.arange(self.h, device=self.device, dtype=torch.int32)

    def change_layout(self, action, owner, req_id, packed, dense, position, members=()):
        """Acknowledge migration before the allocator recycles source pages."""
        self._mapping_key = None
        old = self.physical[owner]
        if action in ("pack", "unpack") and position:
            # A physical page owns 2 consecutive logical blocks per local head.
            # Read the whole chunk before writing because unpack can reuse the
            # same physical IDs for the even logical blocks.
            count = cdiv(position, self.block)
            ids = packed if action == "pack" else old
            chunk = max(
                1,
                (4 << 20)
                // (self.h * self.block * 2 * self.d * self.caches[0].element_size()),
            )
            for begin in range(0, cdiv(count, 2), chunk):
                end = min(begin + chunk, cdiv(count, 2))
                logical_end = min(2 * end, count)
                n = logical_end - 2 * begin
                page_ids = torch.tensor(
                    ids[begin:end], device=self.device, dtype=torch.long
                )
                if self.rank == owner:
                    dense_ids = torch.tensor(
                        dense[2 * begin : logical_end],
                        device=self.device,
                        dtype=torch.long,
                    )
                for cache in self.caches:
                    if action == "pack":
                        if self.rank == owner:
                            full = cache.index_select(0, dense_ids)
                            upper = full[:, self.half :].contiguous()
                            local = full[:, : self.half]
                        else:
                            upper = cache.new_empty(
                                n, self.half, self.block, 2 * self.d
                            )
                            local = upper
                        dist.broadcast(upper, group=self.group, group_src=owner)
                        chunks = cache.new_zeros(
                            2 * (end - begin), self.half, self.block, 2 * self.d
                        )
                        chunks[:n].copy_(local)
                        packed_kv = chunks.view(
                            end - begin, 2, self.half, self.block, 2 * self.d
                        ).transpose(1, 2)
                        cache.index_copy_(
                            0,
                            page_ids,
                            packed_kv.reshape(
                                end - begin, self.h, self.block, 2 * self.d
                            ),
                        )
                    else:
                        chunks = cache.index_select(0, page_ids).view(
                            end - begin, self.half, 2, self.block, 2 * self.d
                        )
                        local = chunks.transpose(1, 2).reshape(
                            -1, self.half, self.block, 2 * self.d
                        )[:n]
                        upper = (
                            torch.empty_like(
                                local, memory_format=torch.contiguous_format
                            )
                            if owner == self.rank
                            else local.contiguous()
                        )
                        dist.broadcast(upper, group=self.group, group_src=1 - owner)
                        if owner == self.rank:
                            cache.index_copy_(
                                0, dense_ids, torch.cat((local, upper), dim=1)
                            )
        leaving = action in ("drop", "unpack")
        self.resident[owner] = None if leaving else req_id
        self.physical[owner] = [] if leaving else packed
        self.address[owner] = self.packed_table(self.physical[owner])

    def packed_table(self, ids):
        physical = torch.tensor(ids, dtype=torch.int32, device=self.device)
        # slot = physical_page * H + 2 * local_head + logical_block % 2
        return (
            physical[:, None, None] * self.h
            + self.head_ids[:2][None, :, None]
            + 2 * self.head_ids[None, None, : self.half]
        ).reshape(-1, self.half)

    def stage(
        self,
        rows,
        seq_lens,
        b,
        table,
        *,
        counts=None,
        mixed=False,
        peer_route=None,
        routes=None,
        table_revision=None,
    ):
        stamp = profile.start()
        self.step += 1
        peer = 1 - self.rank
        idx = next(
            (i for i, r in enumerate(rows) if r.req_id == self.resident[self.rank]),
            None,
        )
        pos = rows[idx].position if idx is not None else -1
        counts = [1] * len(rows) if counts is None else counts
        nq = counts[idx] if idx is not None else 0
        if routes is not None:
            peer_route = routes[peer]
        if peer_route is None:
            # Standalone operator callers do not run the vLLM DP handshake.
            routes = [None, None]
            dist.all_gather_object(routes, (pos, nq), group=self.cpu_group)
            peer_route = routes[peer]
        peer_pos, peer_q = peer_route
        if peer_q and self.resident[peer] is None:
            raise RuntimeError("peer is using an unallocated head shard")
        self.mixed = mixed
        if mixed:
            self._mapping_key = None
            self.mixed_args = rows, counts, idx, table, peer_pos, peer_q
            self.write_mask = torch.zeros(b, dtype=torch.bool, device=self.device)
            if idx is not None:
                begin = sum(counts[:idx])
                self.write_mask[begin : begin + nq] = True
            return
        self.write_mask = self.local_mask
        local_groups = b * self.h
        local_used = self.used[:local_groups].view(b, self.h)
        # The gathered dense table has stable storage even when its contents
        # change. Reuse requires the source allocator's explicit revision.
        key = None
        if table_revision is not None:
            key = (
                table_revision,
                table.shape[1],
                b,
                idx,
                tuple((r.req_id, r.position // self.block) for r in rows),
                peer_pos // self.block if peer_q else -1,
            )
        if key is None or self._mapping_key != key:
            rebuild_start = profile.start()
            self.row.fill_(idx if idx is not None else 0)
            self.local_mask.zero_()
            self.has_owner.fill_(idx is not None)
            self.incoming.fill_(bool(peer_q))
            local_used.zero_()
            mapping = self.table[:local_groups].view(b, self.h, self.columns)
            mapping.zero_()
            if rows:
                width = min(table.shape[1], self.columns)
                mapping[: len(rows), :, :width].copy_(
                    table[: len(rows), None, :width] * self.h
                    + self.head_ids[None, :, None]
                )
            if idx is not None:
                page = pos // self.block
                address = self.address[self.rank]
                mapping[idx, : self.half, : page + 1].copy_(address[: page + 1].T)
                self.local_mask[idx] = True
                self.owner_pages.copy_(address[page])
            if peer_q:
                page = peer_pos // self.block
                address = self.address[peer]
                self.table[local_groups : local_groups + self.half, : page + 1].copy_(
                    address[: page + 1].T
                )
                self.remote_pages.copy_(address[page])
            self._mapping_key = key
            self.update_kernel_table(b)
            profile.finish("mapping_rebuild", self.rank, rebuild_start)

        if rows:
            local_used[: len(rows)].copy_(seq_lens[: len(rows), None])
        if idx is not None:
            local_used[idx, self.half :].zero_()
            self.owner_offset.fill_(pos % self.block)
        self.used[local_groups : local_groups + self.half].fill_(
            peer_pos + 1 if peer_q else 0
        )
        if peer_q:
            self.offset.fill_(peer_pos % self.block)
        stamp = profile.finish("mapping", self.rank, stamp)
        if profile.KV_DIRECTORY:
            self.kv_work = profile.KVWork(
                self.h * sum(r.position + 1 for i, r in enumerate(rows) if i != idx),
                self.half * ((pos + 1 if nq else 0) + (peer_pos + 1 if peer_q else 0)),
                int(bool(nq)) + int(bool(peer_q)),
            )
        if not self.plan_splits:
            self.prepare_decode_metadata(b, return_row=idx)
            profile.finish("decode_metadata", self.rank, stamp)
            return
        lengths = [r.position + 1 for r in rows] + [max(1, peer_pos + 1)]
        heads = [self.half if i == idx else self.h for i in range(len(rows))] + [
            self.half
        ]
        counts = self.split_counts(lengths, heads)
        splits = [n for n in counts[:-1] for _ in range(self.h)]
        splits += [1] * ((b - len(rows)) * self.h) + [counts[-1]] * self.half
        stamp = profile.finish("split_plan", self.rank, stamp)
        async_tensor_h2d(splits, out=self.splits[: len(splits)])

        stamp = profile.finish("split_upload", self.rank, stamp)
        self.prepare_decode_metadata(b, return_row=idx)
        profile.finish("decode_metadata", self.rank, stamp)

    def split_counts(self, lengths: list[int], heads: list[int]) -> tuple[int, ...]:
        counts = tuple(self.policy.splits(
            lengths,
            heads,
            block_n=self.split_block_n,
            sms=self.sms,
            limit=self.limit,
            rank=self.rank,
            step=self.step,
        ))
        if len(counts) != len(lengths) or any(
            not isinstance(n, Integral) or not 1 <= n <= self.limit for n in counts
        ):
            raise ValueError("head_tp policy returned invalid split counts")
        return counts

    def stage_split_spans(self, spans: list[tuple[int, int, int]], total: int) -> None:
        if not self.plan_splits:
            return
        splits = [1] * total
        if spans:
            counts = self.split_counts(
                [length for _, _, length in spans], [heads for _, heads, _ in spans]
            )
            for (start, heads, _), count in zip(spans, counts, strict=True):
                splits[start : start + heads] = [count] * heads
        async_tensor_h2d(splits, out=self.splits[:total])

    def prepare_decode_metadata(self, batch_size, *, return_row=None):
        """Stage one rank-local FA3 launch plan before executing any layer."""
        # With no local owner, discard the return in the spare row. This
        # index also has to match the bucket during dummy graph capture.
        self.return_row.fill_(batch_size if return_row is None else return_row)
        if self.metadata_buffer is None:
            return
        from vllm.vllm_flash_attn.flash_attn_interface import get_scheduler_metadata

        n = batch_size * self.h + self.shard_slots
        meta = get_scheduler_metadata(
            batch_size=n,
            max_seqlen_q=1,
            max_seqlen_k=self.max_len,
            num_heads_q=self.q_per_k,
            num_heads_kv=1,
            headdim=self.d,
            cache_seqlens=self.used[:n],
            cu_seqlens_q=self.cu_q[: n + 1],
            page_size=self.block,
            num_splits=self.limit,
            row_split_counts=self.splits[:n],
        )
        self.scheduler_metadata = self.metadata_buffer[: meta.numel()]
        self.scheduler_metadata.copy_(meta)

    def update_kernel_table(self, batch_size):
        if self.kernel_page_offsets is not None:
            rows = batch_size * self.h + self.shard_slots
            expand_head_pages(
                self.table[:rows],
                self.kernel_page_offsets,
                self.max_len,
                self.kernel_page_size,
                out=self.kernel_table[:rows],
            )

    def attend_chunk(self, cache, scale, query, address, pos, kv=None):
        from vllm.vllm_flash_attn.flash_attn_interface import flash_attn_varlen_func

        d, g = self.d, self.q_per_k
        pages = cache.view(-1, self.block, 2 * d)
        key, value = pages.view(-1, self.kernel_page_size, 1, 2 * d).split(
            d, dim=-1
        )

        nq, heads = query.shape[:2]
        if kv is not None:
            positions = torch.arange(pos, pos + nq, device=self.device)
            pages[
                address[positions // self.block].long(),
                (positions % self.block)[:, None],
            ] = kv
        queries = query.transpose(0, 1).reshape(heads * nq, g, d).contiguous()
        cu = torch.arange(heads + 1, device=self.device, dtype=torch.int32) * nq
        length = pos + nq
        page_table = address[: cdiv(length, self.block)].T.contiguous()
        if page_table.stride(-1) != 1:
            # PyTorch ignores the strides of size-one dimensions when testing
            # contiguity. The paged FlashAttention ABI checks the stride itself.
            page_table = page_table.clone(memory_format=torch.contiguous_format)
        if self.kernel_page_offsets is not None:
            page_table = expand_head_pages(
                page_table, self.kernel_page_offsets, length, self.kernel_page_size
            )
        max_seqlen_k = (
            cdiv(length, self.kernel_page_size) * self.kernel_page_size
            if self.fa_version == 4 and self.d == 256 and not self.fa4_explicit_splits
            else length
        )
        out = flash_attn_varlen_func(
            queries,
            key,
            value,
            max_seqlen_q=nq,
            cu_seqlens_q=cu,
            max_seqlen_k=max_seqlen_k,
            seqused_k=torch.full(
                (heads,), pos + nq, device=self.device, dtype=torch.int32
            ),
            block_table=page_table,
            softmax_scale=scale,
            causal=True,
            fa_version=self.fa_version,
        )
        return out.view(heads, nq, g, d).transpose(0, 1)

    def mixed_forward(self, q, k, v, cache, output, scale):
        """Chunked causal prefill and mixed batches with bounded Q/K/V exchange."""
        rows, counts, idx, table, peer_pos, peer_n = self.mixed_args
        n = counts[idx] if idx is not None else 0
        start = sum(counts[:idx]) if idx is not None else 0
        h, g, d = self.h, self.q_per_k, self.d
        width = max(n, peer_n, 1)
        grouped = q.view(-1, h, g, d)
        packet = q.new_zeros(width, self.half, g + 2, d)
        if n:
            sl = slice(start, start + n)
            packet[:n, :, :g] = grouped[sl, self.half :]
            packet[:n, :, g] = k[sl, self.half :]
            packet[:n, :, g + 1] = v[sl, self.half :]
        remote = self._exchange(packet)
        output.zero_()
        dest = output.view(-1, h, g, d)
        offset = 0
        for i, (r, num) in enumerate(zip(rows, counts)):
            sl = slice(offset, offset + num)
            if i == idx:
                dest[sl, : self.half] = self.attend_chunk(
                    cache,
                    scale,
                    grouped[sl, : self.half],
                    self.address[self.rank],
                    r.position,
                    torch.cat((k[sl, : self.half], v[sl, : self.half]), dim=-1),
                )
            else:
                addr = table[i, :, None] * h + self.head_ids
                dest[sl] = self.attend_chunk(
                    cache, scale, grouped[sl], addr, r.position
                )
            offset += num
        returns = q.new_zeros(width, self.half, g, d)
        if peer_n:
            returns[:peer_n] = self.attend_chunk(
                cache,
                scale,
                remote[:peer_n, :, :g],
                self.address[1 - self.rank],
                peer_pos,
                remote[:peer_n, :, g:].reshape(peer_n, self.half, 2 * d),
            )
        recv = self._exchange(returns)
        if n:
            dest[start : start + n, self.half :] = recv[:n]
        return output

    def _gather(self, packet):
        output = packet.new_empty((self.world * packet.shape[0], *packet.shape[1:]))
        dist.all_gather_into_tensor(output, packet.contiguous(), group=self.group)
        return output

    def _exchange(self, data):
        """Both ranks execute the same two NCCL collectives in every layer."""
        gathered = data.new_empty((2 * data.shape[0], *data.shape[1:]))
        dist.all_gather_into_tensor(gathered, data.contiguous(), group=self.group)
        return gathered.chunk(2)[1 - self.rank]

    def paged_decode(self, queries, key, value, scale, *, out=None):
        from vllm.vllm_flash_attn.flash_attn_interface import flash_attn_varlen_func

        n = queries.shape[0]
        if self.kernel_page_size != self.block:
            key = key.unflatten(1, (-1, self.kernel_page_size)).flatten(0, 1)
            value = value.unflatten(1, (-1, self.kernel_page_size)).flatten(0, 1)
        width = cdiv(self.max_len, self.kernel_page_size)
        max_seqlen_k = (
            width * self.kernel_page_size
            if self.fa_version == 4 and self.d == 256 and not self.fa4_explicit_splits
            else self.max_len
        )
        return flash_attn_varlen_func(
            queries,
            key,
            value,
            max_seqlen_q=1,
            cu_seqlens_q=self.cu_q[: n + 1],
            max_seqlen_k=max_seqlen_k,
            seqused_k=self.used[:n],
            block_table=self.kernel_table[:n, :width],
            softmax_scale=scale,
            causal=False,
            fa_version=self.fa_version,
            num_splits=self.limit,
            scheduler_metadata=self.scheduler_metadata,
            prepared_row_splits=self.fa_version == 3,
            fa4_split_counts=self.splits[:n]
            if self.fa4_explicit_splits and self.plan_splits
            else None,
            out=out,
        )

    def write_decode_kv(self, k, v, cache, slots):
        from vllm.v1.worker.gpu.head_tp_kernels import write_kv

        write_kv(k, v, cache, slots, self)

    def forward(self, q, k, v, cache, output, scale, *, local_kv_written=False):
        b = q.shape[0]
        if self.mixed:
            return self.mixed_forward(q, k, v, cache, output[:b], scale)

        from vllm.v1.worker.gpu.head_tp_kernels import (
            prepare_queries_and_packet,
            receive,
        )

        h, half, d, g = self.h, self.half, self.d, self.q_per_k
        if not local_kv_written:
            # Standalone callers historically update ordinary rows themselves.
            self.write_decode_kv(k, v, cache, self.empty_slots)
        queries = self.query_workspace[: b * h + half]
        prepare_queries_and_packet(q, k, v, queries, self.send_packet, self)
        remote = self._exchange(self.send_packet)
        receive(remote, queries[b * h :], cache, self)
        key, value = cache.view(-1, self.block, 1, 2 * d).split(d, dim=-1)
        # First b rows are the caller's visible O. The spare row holds the
        # outgoing half, and its upper half sinks returns on a helper-only rank.
        direct = (
            output.shape == (b + 1, h * g, d)
            and output.dtype == q.dtype
            and output.is_contiguous()
        )
        storage = output if direct else q.new_empty((b + 1, h * g, d))
        attn = storage.view(-1, g, d)[: b * h + half]
        self.paged_decode(queries, key, value, scale, out=attn)
        returned = self._exchange(attn[-half:])
        storage[:, half * g :].index_copy_(
            0, self.return_row, returned.view(1, half * g, d)
        )
        if not direct:
            output[:b].view(b, h * g, d).copy_(storage[:b])
        return output[:b]
