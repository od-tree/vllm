# SPDX-License-Identifier: Apache-2.0
"""Bounded streaming decode over an executor's existing worker queues."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor
    from torch.distributed import ProcessGroup

    from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
    from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput


def continues_decode_quantum(schedule: "SchedulerOutput | None") -> bool:
    """A native step with a batch transition can run as the last grant."""
    if schedule is None:
        return True
    return (
        not schedule.scheduled_new_reqs
        and not schedule.scheduled_cached_reqs.resumed_req_ids
        and not schedule.preempted_req_ids
        and not schedule.finished_req_ids
        and not schedule.scheduled_encoder_inputs
        and not schedule.has_structured_output_requests
        and not schedule.scheduled_spec_decode_tokens
        and all(n == 1 for n in schedule.num_scheduled_tokens.values())
    )


def agree_decode_quantum(
    vote: "Tensor",
    process_group: "ProcessGroup",
    dp_size: int,
    *,
    local_ready: bool,
    has_work: bool,
) -> bool:
    import torch.distributed as dist

    vote[0] = int(local_ready)
    vote[1] = int(has_work)
    dist.all_reduce(vote, group=process_group)
    return vote[0].item() == dp_size and vote[1].item() > 0


@dataclass(frozen=True)
class DecodeQuantumStep:
    # A missing local plan still advances the shared worker collective with
    # a dummy pass. A bare None on the command stream closes the quantum.
    schedule: "SchedulerOutput | None"
    grammar: "GrammarOutput | None" = None


@dataclass(frozen=True)
class StartDecodeQuantum:
    steps: int
    first: DecodeQuantumStep


class DecodeQuantum:
    """Engine side of a worker loop with one result for each granted step."""

    def __init__(
        self,
        steps: int,
        send: Callable[[StartDecodeQuantum | DecodeQuantumStep | None], None],
        receive: Callable[[], "ModelRunnerOutput | None"],
    ):
        if steps < 1:
            raise ValueError("A decode quantum requires a positive step budget")
        self.steps = steps
        self.send = send
        self.receive = receive
        self.executed = 0
        self.failed = False
        self.closed = False

    def step(
        self, schedule: "SchedulerOutput | None", grammar: "GrammarOutput | None"
    ) -> "ModelRunnerOutput | None":
        if self.closed or self.failed or self.executed == self.steps:
            raise RuntimeError("Decode quantum has no remaining step grant")
        grant = DecodeQuantumStep(schedule, grammar)
        try:
            self.send(grant if self.executed else StartDecodeQuantum(self.steps, grant))
            result = self.receive()
        except BaseException:
            self.failed = True
            raise
        self.executed += 1
        return result

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        if not self.executed or self.failed:
            return
        if self.executed < self.steps:
            self.send(None)
        if self.receive() is not None:
            raise RuntimeError("Missing worker decode quantum close acknowledgment")

    def run(
        self, execute: Callable[["DecodeQuantum"], bool], agree: Callable[[bool], bool]
    ) -> bool:
        """Grant one step at a time and return whether the cohort stayed stable."""
        for step in range(self.executed, self.steps):
            ready = execute(self)
            if self.executed != step + 1:
                raise RuntimeError(
                    "Expected exactly one result per decode quantum grant"
                )
            if not agree(ready):
                return False
        return True


def serve_decode_quantum(
    start: StartDecodeQuantum,
    receive: Callable[[], DecodeQuantumStep | None],
    execute: Callable[
        [DecodeQuantumStep], "AsyncModelRunnerOutput | ModelRunnerOutput | None"
    ],
    publish: Callable[["AsyncModelRunnerOutput | ModelRunnerOutput | None"], None],
    fence: Callable[[], None],
) -> None:
    """Worker side. Do not launch another token without a new engine grant."""
    if start.steps < 1:
        raise ValueError("A decode quantum requires a positive step budget")
    grant = start.first
    for step in range(start.steps):
        if not isinstance(grant, DecodeQuantumStep):
            raise RuntimeError("Invalid worker decode quantum grant")
        publish(execute(grant))
        if step + 1 < start.steps:
            grant = receive()
            if grant is None:
                break
    fence()
    publish(None)
