# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace

import pytest

from vllm.v1.head_tp_admission import AdmissionRow, LoadAdmission


def row(name, length, **kwargs):
    return replace(AdmissionRow(name, length, 0, 142, True), **kwargs)


@pytest.mark.parametrize("owner", [0, 1])
def test_split_only_when_the_critical_rank_benefits(owner):
    policy = LoadAdmission({}, 1024)
    long = row("long", 141698)
    loads = [[], []]
    loads[owner] = [long] + [row(f"bg{i}", 16384) for i in range(4)]
    loads[1 - owner] = [row(f"bg{i}", 16384) for i in range(4)]
    assert policy.choose(loads, [None, None]) == (owner, "long")
    loads[1 - owner].append(row("other", 141698))
    assert policy.choose(loads, [None, None]) is None


def test_short_and_short_lived_rows_stay_local():
    policy = LoadAdmission({}, 1024)
    for r in (
        row("short", 513),
        row("almost_done", 141698, history=141690, remaining=2),
        row("out_of_capacity", 141698, eligible=False),
    ):
        assert policy.choose([[r], []], [None, None]) is None


def test_migration_changes_admission_and_retention():
    policy = LoadAdmission({}, 1024)
    r = row("long", 141698)
    assert policy.choose([[r], []], [None, None]) == (0, "long")
    existing = replace(r, history=r.length)
    assert policy.choose([[existing], []], [None, None]) is None
    assert policy.choose([[existing], []], ["long", None]) == (0, "long")
    # A short remaining horizon cannot amortize even an unprofitable exit.
    assert policy.choose([[existing], [row("peer", r.length)]], ["long", None]) == (
        0,
        "long",
    )
    patient = LoadAdmission({"horizon": 512}, 1024)
    assert (
        patient.choose(
            [[replace(existing, remaining=480)], [row("peer", r.length)]],
            ["long", None],
        )
        is None
    )


def test_best_candidate_can_be_shorter_than_the_longest_request():
    policy = LoadAdmission({"return_fraction": 0}, 1024)
    batches = [
        [row("larger", 200000), row("better", 160000)],
        [row("bg", 200000, eligible=False)],
    ]
    assert policy.choose(batches, [None, None]) == (0, "better")


@pytest.mark.parametrize("owner", [0, 1])
def test_frontend_uses_context_work_for_the_selected_owner(owner):
    policy = LoadAdmission({}, 1024)
    contexts = [0, 0]
    assert policy.suggest(contexts, owner, 109042, 120)
    contexts[1 - owner] = 109042
    assert not policy.suggest(contexts, owner, 109042, 120)
    assert not policy.suggest([0, 0], owner, 256, 120)


def test_helper_rank_zero_survives_engine_request_conversion():
    from vllm import SamplingParams
    from vllm.v1.engine import EngineCoreRequest
    from vllm.v1.request import Request

    message = EngineCoreRequest(
        request_id="req",
        prompt_token_ids=[1, 2],
        mm_features=None,
        sampling_params=SamplingParams(max_tokens=8),
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=1,
        head_tp_helper_rank=0,
    )
    assert Request.from_engine_core_request(message, block_hasher=None).head_tp_proposed
    message.head_tp_helper_rank = None
    assert not Request.from_engine_core_request(
        message, block_hasher=None
    ).head_tp_proposed


def test_width_choices_follow_load_and_block_capacity():
    from vllm.v1.head_tp_admission import supported_tp_sizes

    policy = LoadAdmission({"kv_tokens_per_us": 1, "split_overhead_us": 100}, 1024)
    widths = supported_tp_sizes(4, 4)
    assert widths == (2, 4)
    assert supported_tp_sizes(6, 6, [6, 2, 3]) == (2, 3, 6)
    with pytest.raises(ValueError):
        supported_tp_sizes(4, 4, [3])
    kwargs = dict(available=[True] * 4, block_size=256, token_budget=1025)
    assert policy.select_group([0] * 4, 3, 600, widths, **kwargs) == (3, 0)
    assert policy.select_group([0] * 4, 3, 6000, widths, **kwargs) == (3, 0, 1, 2)
    # ceil(1025/(2*256))=3; only owner 3 and helpers 2/1 fit.
    assert policy.select_group(
        [0, 9, 1, 0], 3, 6000, (2,), free_pages=[0, 3, 3, 3], **kwargs
    ) == (3, 2)
    assert not policy.select_group(
        [0] * 4, 3, 6000, (4,), free_pages=[1, 20, 20, 20], required=True, **kwargs
    )


def test_tp2_and_tp4_can_coexist_on_disjoint_busy_ranks():
    policy = LoadAdmission({}, 1024)
    loads = [6, 1, 9, 2, 7, 3]
    available = [True] * 6
    first = policy.select_group(loads, 2, 512, (2,), available=available, required=True)
    assert first == (2, 1)
    for rank in first:
        available[rank] = False
    second = policy.select_group(
        loads, 5, 512, (4,), available=available, required=True
    )
    assert second == (5, 3, 0, 4)
    assert not policy.select_group(
        loads, 1, 512, (2,), available=available, required=True
    )


def test_joint_owner_competes_with_the_best_fixed_owner():
    from itertools import combinations

    from vllm.v1.head_tp_admission import RankWork

    policy = LoadAdmission({"split_overhead_us": 0}, 1024)
    loads = [100000, 10000, 10000, 10000]
    kwargs = dict(
        owner_order=[0, 1, 2, 3],
        available=[True] * 4,
        free_pages=[999] * 4,
        capacity=[999] * 4,
        token_budget=120000,
        block_size=256,
        required=True,
    )
    group = policy.joint_group(loads, 120000, (2,), pinned=None, **kwargs)
    assert group == (1, 2)

    def peak(members):
        return max(
            v + (120000 / len(members) if r in members else 0)
            for r, v in enumerate(loads)
        )

    assert peak(group) == min(peak(g) for g in combinations(range(4), 2)) == 100000
    assert peak(policy.joint_group(loads, 120000, (2,), pinned=0, **kwargs)) == 160000
    work = [0.0] * 4
    RankWork(450, 120000, (2, 0), 99, 100).distribute(work, 2)
    assert work == [60000, 0, 60450, 0]


def test_provisional_work_reconciles_with_actual_placement_once():
    from vllm.v1.head_tp_admission import JointRouter, RankWork

    router = JointRouter(4, client=7)
    t = router.reserve("long", (1, 3), 1000, 2)
    router.reserve("short", (0,), 20, 1)
    assert router.view()[0] == [20, 500, 0, 500]
    # Engine accepted a different helper. Ignore an older snapshot afterwards.
    report = RankWork(10, 1010, (1, 2), 51, 100, ((7, t),))
    router.observe(1, 12, report)
    router.observe(1, 11, RankWork(0, 0, (), 100, 100))
    assert router.view()[0] == [20, 515, 505, 0]
    assert router.view()[1] == [True, False, False, True]
    assert set(router.pending) == {"short"}
    # A second frontend's ticket number is independent.
    router.observe(0, 13, RankWork(0, 0, (), 100, 100, ((8, t + 1),)))
    assert "short" in router.pending


def test_joint_pages_and_local_execution_while_helping():
    policy = LoadAdmission({}, 1024)
    kwargs = dict(
        pinned=None,
        owner_order=[1, 0],
        available=[False, True],
        token_budget=512,
        block_size=256,
        capacity=[3, 3],
    )
    assert policy.joint_group([0, 50], 10, (1, 2), free_pages=[2, 2], **kwargs) == (0,)
    assert policy.joint_group([0, 50], 10, (1,), free_pages=[1, 2], **kwargs) == (1,)
    assert not policy.joint_group(
        [0, 50], 10, (2,), free_pages=[2, 2], required=True, **kwargs
    )
