"""Install the Qwen3.5 synthetic-history fixture in a disposable checkout."""

import argparse
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--repo", type=Path, default=Path("/opt/headtp/vllm"))
root = parser.parse_args().repo / "vllm"
changes: dict[Path, str] = {}


def edit(rel, before, after):
    p = root / rel
    s = changes[p] if p in changes else p.read_text()
    assert s.count(before) == 1, (rel, before)
    changes[p] = s.replace(before, after, 1)


def append(rel, code):
    p = root / rel
    changes[p] = (changes[p] if p in changes else p.read_text()) + code

edit("v1/engine/core.py",
'''                or vllm_config.kv_transfer_config is not None
            ):
                raise ValueError("packed head-TP requires V2 with worker-local KV")''',
'''                or (
                    vllm_config.kv_transfer_config is not None
                    and not (
                        vllm_config.kv_transfer_config.kv_connector == "DecodeBenchConnector"
                        and vllm_config.kv_transfer_config.get_from_extra_config(
                            "qwen35_synthetic_history", False
                        )
                    )
                )
            ):
                raise ValueError("packed head-TP requires V2 with worker-local KV")''')
edit("v1/core/head_tp_storage.py",
'''        self.manager = engine.scheduler.kv_cache_manager
''',
'''        self.manager = engine.scheduler.kv_cache_manager
        transfer = engine.vllm_config.kv_transfer_config
        self.manager.qwen35_synthetic_history = bool(
            transfer and transfer.kv_connector == "DecodeBenchConnector"
            and transfer.get_from_extra_config("qwen35_synthetic_history", False)
        )
        if self.manager.qwen35_synthetic_history:
            self.manager.synthetic_stale_leases = set()
''')
edit("v1/core/sched/scheduler.py",
'''    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        sched_start = profile.start()''',
'''    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        transfer = self.vllm_config.kv_transfer_config
        if transfer and transfer.kv_connector == "DecodeBenchConnector" and (
            transfer.get_from_extra_config("qwen35_force_preemption_probe", False)
        ):
            for request in self.running:
                params = request.sampling_params
                after = (params.extra_args or {}).get("synthetic_preempt_after") if params else None
                if (
                    type(after) is int
                    and 0 < after <= request.num_output_tokens < request.max_tokens
                    and not request.num_preemptions
                    and self._request_blocks_can_be_freed(request)
                ):
                    logger.info(
                        "synthetic_force_preempt rid=%s committed=%d in_flight=%d",
                        request.request_id, request.num_output_tokens,
                        request.num_in_flight_tokens,
                    )
                    self.running.remove(request)
                    self._preempt_request(request, time.monotonic())
                    break
        sched_start = profile.start()''')
edit("v1/core/sched/scheduler.py",
'''                kv = self.kv_cache_manager
                if (
                    kv.head_tp_offers is not None''',
'''                kv = self.kv_cache_manager
                if request_id in getattr(kv, "synthetic_stale_leases", ()):
                    # Drop/refill the lease at the next fenced DP wave. The
                    # old worker route must not serve a new allocation.
                    kv.head_tp_offers[request_id] = None
                    skip_request(request_queue)
                    continue
                if (
                    kv.head_tp_offers is not None''')
edit("v1/core/sched/scheduler.py",
'''        self._reset_head_tp_request(request)
        if self.aux_output_connector is not None:
            self.aux_output_connector.request_finished(request)
        self._free_request_blocks(request)''',
'''        kv = self.kv_cache_manager
        if getattr(kv, "qwen35_synthetic_history", False) and kv.is_head_sharded(
            request.request_id
        ):
            kv.synthetic_stale_leases.add(request.request_id)
        self._reset_head_tp_request(request)
        if self.aux_output_connector is not None:
            self.aux_output_connector.request_finished(request)
        self._free_request_blocks(request)''')
edit("v1/core/head_tp_storage.py",
'''                if owner == self.rank:
                    if self.slot_limit > 1:
                        del self.manager.packed_slots[lease.request]''',
'''                if owner == self.rank:
                    if self.manager.qwen35_synthetic_history:
                        self.manager.synthetic_stale_leases.discard(lease.request)
                    if self.slot_limit > 1:
                        del self.manager.packed_slots[lease.request]''')
edit("v1/core/kv_cache_manager.py",
'''        if self.is_head_sharded(request.request_id):
            if num_new_computed_tokens or num_external_computed_tokens:
                raise ValueError("packed KV cannot adopt full-head prefix blocks")
            end = min(
                self.max_model_len,
                request.num_computed_tokens + num_new_tokens + num_lookahead_tokens,
            )''',
'''        if self.is_head_sharded(request.request_id):
            synthetic = getattr(self, "qwen35_synthetic_history", False)
            if num_new_computed_tokens or (num_external_computed_tokens and not synthetic):
                raise ValueError("packed KV cannot adopt full-head prefix blocks")
            end = min(
                self.max_model_len,
                request.num_computed_tokens + num_external_computed_tokens
                + num_new_tokens + num_lookahead_tokens,
            )''')
edit("v1/core/kv_cache_manager.py",
'''            if num_external_computed_tokens:
                raise ValueError("Hybrid Head-TP requires materialized recurrent state")
            packed_group_id = self.packed_group_id''',
'''            if num_external_computed_tokens and not synthetic:
                raise ValueError("Hybrid Head-TP requires materialized recurrent state")
            packed_group_id = self.packed_group_id''')
edit("v1/core/kv_cache_manager.py",
'''                skip_zeroing_group_ids=skip_zeroing_group_ids,
            )

        new_blocks = self.coordinator.allocate_new_blocks(''',
'''                skip_zeroing_group_ids=skip_zeroing_group_ids,
                packed_group_id=packed_group_id,
            )

        new_blocks = self.coordinator.allocate_new_blocks(''')
edit("v1/core/kv_cache_coordinator.py",
'''        skip_zeroing_group_ids: tuple[int, ...] = (),
    ) -> None:
        """Add the new computed blocks''',
'''        skip_zeroing_group_ids: tuple[int, ...] = (),
        packed_group_id: int | None = None,
    ) -> None:
        """Add the new computed blocks''')
edit("v1/core/kv_cache_coordinator.py",
'''        if num_external_computed_tokens > 0:
            for i, manager in enumerate(self.single_type_managers):
                manager.allocate_external_computed_blocks(''',
'''        if num_external_computed_tokens > 0:
            for i, manager in enumerate(self.single_type_managers):
                if i == packed_group_id:
                    continue
                manager.allocate_external_computed_blocks(''')
edit("v1/worker/gpu_worker.py",
'''        if owner == runner.dp_rank and action in ("pack", "unpack"):
''',
'''        transfer = runner.vllm_config.kv_transfer_config
        if (action == "pack" and packed and transfer
            and transfer.kv_connector == "DecodeBenchConnector"
            and transfer.get_from_extra_config("qwen35_synthetic_history", False)):
            if dense or position:
                raise RuntimeError("synthetic packed history only supports initial admission")
            device = backend.caches[0].device
            indices = torch.tensor(packed, device=device, dtype=torch.long)
            for cache in backend.caches:
                cache.index_fill_(0, indices, 0.015)
            logger.info("synthetic_packed_fill rid=%s rank=%d owner=%d blocks=%d",
                        req_id, runner.dp_rank, owner, len(packed))
            if transfer.get_from_extra_config("qwen35_synthetic_probe", False):
                probes=getattr(runner,"_qwen35_packed_probes",{})
                probes[req_id]=(backend.caches[0],packed[0],runner.dp_rank)
                runner._qwen35_packed_probes=probes
        if action=="drop":
            getattr(runner,"_qwen35_packed_probes",{}).pop(req_id,None)
            if packed and transfer and transfer.get_from_extra_config(
                "qwen35_synthetic_probe", False
            ):
                logger.info("synthetic_packed_drop rid=%s rank=%d", req_id, runner.dp_rank)
        if owner == runner.dp_rank and action in ("pack", "unpack"):
''')
append("distributed/kv_transfer/kv_connector/v1/decode_bench_connector.py", '''

# Restricted service-benchmark fixture. Logical history is N-1 positions of
# constant attention K/V and an explicit finite conv/recurrent initial state.
# Only allocated block IDs are written because hybrid cache groups alias a pool.
_synthetic_sched_match = DecodeBenchConnectorScheduler.get_num_new_matched_tokens
_synthetic_sched_alloc = DecodeBenchConnectorScheduler.update_state_after_alloc
_synthetic_worker_fill = DecodeBenchConnectorWorker.start_fill_kv
_synthetic_init = DecodeBenchConnector.__init__


def _qwen35_init(self, vllm_config, role, kv_cache_config):
    _synthetic_init(self, vllm_config, role, kv_cache_config)
    extra = vllm_config.kv_transfer_config
    if not extra.get_from_extra_config("qwen35_synthetic_history", False):
        if extra.get_from_extra_config("qwen35_force_preemption_probe", False):
            raise ValueError("synthetic preemption probe requires synthetic history")
        return
    if not vllm_config.use_v2_model_runner:
        raise ValueError("synthetic history replay requires Model Runner V2")
    if vllm_config.cache_config.enable_prefix_caching:
        raise ValueError("synthetic history requires prefix caching disabled")
    if vllm_config.speculative_config is not None:
        raise ValueError("synthetic history requires ordinary autoregressive decode")
    from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec
    from vllm.v1.head_tp import packed_attention_group
    group_id = packed_attention_group(kv_cache_config)
    non_attention = [
        group.kv_cache_spec for i, group in enumerate(kv_cache_config.kv_cache_groups)
        if i != group_id
    ]
    if not isinstance(kv_cache_config.kv_cache_groups[group_id].kv_cache_spec, FullAttentionSpec):
        raise ValueError("synthetic fixture requires one FullAttentionSpec group")
    if not non_attention or not all(
        isinstance(spec, MambaSpec) and spec.mamba_cache_mode == "none"
        for spec in non_attention
    ):
        raise ValueError("synthetic fixture requires native GDN state, cache mode none")
    target = self.connector_scheduler or self.connector_worker
    target._qwen35_fixture_group = group_id
    if self.connector_worker is not None:
        target._qwen35_fixture_layers = vllm_config.compilation_config.static_forward_context
    target._qwen35_fixture_probe = extra.get_from_extra_config("qwen35_synthetic_probe", False)
    target._qwen35_head_enabled = bool(vllm_config.additional_config.get("head_tp",{}).get("enabled"))


def _qwen35_match(self, request, num_computed_tokens):
    if not hasattr(self, "_qwen35_fixture_group"):
        return _synthetic_sched_match(self, request, num_computed_tokens)
    if num_computed_tokens or request.resumable or request.mm_features:
        raise ValueError("synthetic history requires an uncached, non-resumable text prompt")
    # Replay starts at the last original prompt token, even on a retry.
    # The native V2 scheduler replays all committed output ids after this
    # boundary and masks sampling until it reaches the end of the replay.
    return max(0, request.num_prompt_tokens - 1), False


def _qwen35_alloc(self, request, blocks, num_external_tokens):
    group = getattr(self,"_qwen35_fixture_group",None)
    if group is None:
        return _synthetic_sched_alloc(self, request, blocks, num_external_tokens)
    if not num_external_tokens:
        return
    if num_external_tokens != request.num_prompt_tokens - 1:
        raise RuntimeError("synthetic decode must leave exactly the last prompt token")
    selected = tuple([b.block_id for b in g if not b.is_null] for g in blocks.blocks)
    if any(len(ids)!=1 for i,ids in enumerate(selected) if i!=group):
        raise RuntimeError(f"synthetic GDN requires one allocated state page per group: {selected!r}")
    block_size = self.group_block_sizes[group]
    allocated = blocks.blocks[group]
    if not cdiv(request.num_prompt_tokens, block_size) <= len(allocated) <= cdiv(
        request.num_tokens, block_size
    ):
        raise RuntimeError("unexpected full attention block table length")
    if len(selected[group]) != len(allocated) and not (
        self._qwen35_head_enabled and not selected[group]
    ):
        raise RuntimeError("full attention history pages are absent or incomplete")
    self._pending_fills[request.request_id] = (selected, num_external_tokens)
    logger.info("synthetic_history rid=%s prompt=%d external=%d first_position=%d "
                "preemptions=%d replay_output=%d blocks=%s",
                request.request_id,request.num_prompt_tokens,num_external_tokens,num_external_tokens,
                request.num_preemptions, request.num_output_tokens,
                tuple(map(len,selected)))


def _qwen35_fill(self, metadata):
    group = getattr(self,"_qwen35_fixture_group",None)
    if group is None:
        return _synthetic_worker_fill(self,metadata)
    assert self.kv_caches is not None
    self._qwen35_pending_probe = []
    for rid,(blocks,n) in metadata.reqs_to_fill.items():
        for i,block_ids in enumerate(blocks):
            if not block_ids:
                continue
            for name in self.group_to_layers[i]:
                cache=self._qwen35_fixture_layers[name].kv_cache
                views=(cache,) if isinstance(cache,torch.Tensor) else tuple(cache)
                values=(0.015,) if i==group else (0.015625,0.000244140625)
                if len(views)!=len(values):
                    raise RuntimeError(
                        f"unexpected GDN or KV cache tensor arity: group={i}, "
                        f"layer={name}, observed={[(tuple(v.shape),str(v.dtype)) for v in views]}"
                    )
                for tensor,value in zip(views,values,strict=True):
                    if min(block_ids)<=0 or max(block_ids)>=tensor.shape[0]:
                        raise RuntimeError("synthetic fill must address real allocated pages")
                    ids=torch.tensor(block_ids,device=tensor.device,dtype=torch.long)
                    tensor.index_fill_(0,ids,value)
                if i!=group and self._qwen35_fixture_probe and name==self.group_to_layers[i][0]:
                    state=views[1][block_ids[0]].reshape(-1)[:16]
                    self._qwen35_pending_probe.append((rid,i,state,state.clone()))


DecodeBenchConnector.__init__ = _qwen35_init
DecodeBenchConnectorScheduler.get_num_new_matched_tokens = _qwen35_match
DecodeBenchConnectorScheduler.update_state_after_alloc = _qwen35_alloc
DecodeBenchConnectorWorker.start_fill_kv = _qwen35_fill
''')

append("v1/worker/gpu/model_runner.py", '''

_qwen35_synthetic_execute=GPUModelRunner.execute_model
def _qwen35_execute_probe(self,*args,**kwargs):
    output=_qwen35_synthetic_execute(self,*args,**kwargs)
    from vllm.distributed.kv_transfer import get_kv_transfer_group, has_kv_transfer_group
    if not has_kv_transfer_group():
        return output
    worker=getattr(get_kv_transfer_group(),"connector_worker",None)
    if worker is not None and getattr(worker,"_qwen35_fixture_probe",False):
        for rid,group,state,before in getattr(worker,"_qwen35_pending_probe",[]):
            changed=bool((state!=before).any().item())
            finite=bool(torch.isfinite(state).all().item())
            if not changed or not finite:
                raise RuntimeError(f"synthetic GDN did not update finite state: {rid}, group={group}")
            logger.info("synthetic_state_update rid=%s group=%s changed=%s finite=%s",
                        rid,group,changed,finite)
        worker._qwen35_pending_probe=[]
        for rid,(cache,block,rank) in getattr(self,"_qwen35_packed_probes",{}).items():
            observed=float(cache[block,0,0,0].item())
            if abs(observed-0.015)>0.0001:
                raise RuntimeError(f"packed synthetic history changed at a prior position: {rid}, {rank}, {observed}")
            logger.info("synthetic_packed_probe rid=%s rank=%d value=%f",rid,rank,observed)
        self._qwen35_packed_probes={}
    return output
GPUModelRunner.execute_model=_qwen35_execute_probe
''')

for path, source in changes.items():
    compile(source, str(path), "exec")
for path, source in changes.items():
    path.write_text(source)
