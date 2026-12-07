# SPDX-License-Identifier: Apache-2.0

from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path
from queue import Queue
from threading import Event

import pytest
import torch
import torch.distributed as dist

from vllm import SamplingParams
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.utils import check_stop
from vllm.v1.executor.decode_quantum import (
    DecodeQuantum,
    DecodeQuantumStep,
    StartDecodeQuantum,
    agree_decode_quantum,
    continues_decode_quantum,
    serve_decode_quantum,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request

pytestmark = pytest.mark.cpu_test


def _test_rank(rank, rendezvous):
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=20),
    )
    vote = torch.zeros(2, dtype=torch.int32)
    try:
        assert not agree_decode_quantum(
            vote, dist.group.WORLD, 2, local_ready=True, has_work=False
        )
        for reason in ("budget", "eos", "cancel", "preempt"):
            _exercise_quantum(rank, vote, reason)
    finally:
        dist.destroy_process_group()


def _exercise_quantum(rank, vote, reason):
    commands = Queue()
    outputs = Queue()
    forwarded = []
    retired = Event()
    aborts = Queue()
    params = SamplingParams(max_tokens=16)
    params.update_from_generation_config({}, eos_token_id=2)
    request = Request("owner", [1], params, None)

    def execute_worker(grant: DecodeQuantumStep):
        forwarded.append(grant)
        if grant.schedule is None:
            return None
        token = 2 if reason == "eos" and len(forwarded) == 2 else 3
        return ModelRunnerOutput(["owner"], {"owner": 0}, [[token]])

    def worker():
        start = commands.get(timeout=10)
        assert isinstance(start, StartDecodeQuantum)
        serve_decode_quantum(
            start,
            lambda: commands.get(timeout=10),
            execute_worker,
            outputs.put,
            retired.set,
        )

    def agree(ready):
        return agree_decode_quantum(
            vote, dist.group.WORLD, 2, local_ready=ready, has_work=rank == 0
        )

    def execute_engine(quantum):
        assert not retired.is_set()
        schedule = None
        if rank == 0:
            schedule = SchedulerOutput.make_empty()
            schedule.num_scheduled_tokens = {"owner": 1}
            schedule.total_num_scheduled_tokens = 1
            if reason == "preempt" and quantum.executed == 1:
                schedule.preempted_req_ids = {"victim"}
        result = quantum.step(schedule, None)
        if rank == 1:
            assert result is None  # Empty helper still consumes every grant.
            return True
        assert result is not None and result.req_ids == ["owner"]
        request.append_output_token_ids(result.sampled_token_ids[0])
        if reason == "cancel" and quantum.executed == 2:
            aborts.put(request.request_id)
        return (
            not check_stop(request, 128)
            and aborts.empty()
            and continues_decode_quantum(schedule)
        )

    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(worker)
        quantum = DecodeQuantum(4, commands.put, lambda: outputs.get(timeout=10))
        try:
            assert agree(True)
            assert quantum.run(execute_engine, agree) == (reason == "budget")
        finally:
            quantum.close()
        future.result(timeout=10)
    assert retired.is_set() and commands.empty() and outputs.empty()
    assert len(forwarded) == quantum.executed == (4 if reason == "budget" else 2)
    if rank == 0:
        assert request.num_output_tokens == quantum.executed


def test_all_dp_ranks_stop_after_eos_cancel_or_preemption(tmp_path: Path):
    torch.multiprocessing.spawn(
        _test_rank, args=((tmp_path / "gloo").as_uri(),), nprocs=2
    )


def test_failed_grant_does_not_consume_another_rpc_response():
    sent = []

    def failed_response():
        raise TimeoutError("worker response")

    quantum = DecodeQuantum(4, sent.append, failed_response)
    with pytest.raises(TimeoutError, match="worker response"):
        quantum.step(None, None)
    quantum.close()
    assert len(sent) == 1 and isinstance(sent[0], StartDecodeQuantum)
