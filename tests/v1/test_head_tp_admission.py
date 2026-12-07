# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace

import pytest

from vllm.v1.head_tp_admission import AdmissionRow, LoadAdmission
from vllm.v1.head_tp_config import HeadTPConfig


def row(name, length, **kwargs):
    return replace(AdmissionRow(name, length, 0, 142, True), **kwargs)


def test_decode_configuration_keeps_topology_defaults():
    pair = HeadTPConfig.from_options({}, 2)
    group = HeadTPConfig.from_options({}, 4)
    assert (pair.admission, pair.tile, pair.max_splits) == ("longest", "minimax", 8)
    assert (group.admission, group.tile, group.max_splits) == ("load", "work", 64)
    assert pair.load_report_interval_s == 0.1
    assert pair.decode_quantum_steps == 1
    assert pair.decode_quantum_ms == 50
    explicit = HeadTPConfig.from_options(
        {"admission": "local", "max_context": 1024, "load_report_interval_ms": 25}, 4
    )
    assert (explicit.admission, explicit.tile) == ("local", "minimax")
    assert explicit.context_limit(4096) == 1024
    assert explicit.load_report_interval_s == 0.025


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("decode_plan_window", True),
        ("decode_quantum_steps", 17),
        ("decode_quantum_ms", float("nan")),
        ("max_packed_requests", 0),
        ("head_splits", [[1, 0]]),
        ("tp_sizes", [1]),
        ("load_report_interval_ms", float("inf")),
    ],
)
def test_decode_configuration_rejects_invalid_options(name, value):
    with pytest.raises(ValueError, match=name):
        HeadTPConfig.from_options({name: value}, 2)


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
        head_tp_members=(1, 0),
        head_tp_head_counts=(1, 3),
    )
    request = Request.from_engine_core_request(message, block_hasher=None)
    assert request.head_tp_proposed and request.head_tp_members == (1, 0)
    assert request.head_tp_head_counts == (1, 3)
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


def test_reported_page_size_rebases_unacknowledged_reservations():
    from vllm.v1.head_tp_admission import JointRouter, RankWork

    router = JointRouter(2, client=0, max_packed_requests=2)
    ticket = router.reserve("long", (0, 1), 309_760, 606, token_budget=310_144)
    router.observe(1, 1, RankWork(0, 0, (), 500, 500, block_size=1280))
    assert router.view()[2][1] == 378  # 122 real attention pages.
    router.observe(
        0,
        2,
        RankWork(0, 309_760, (0, 1), 378, 500, ((0, ticket),), block_size=1280),
    )
    assert "long" not in router.pending
    assert router.view()[0] == [154_880, 154_880]
    assert router.view()[2] == [378, 500]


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
    assert policy.joint_group([0, 50], 10, (1, 2), free_pages=[2, 2], **kwargs) == (1,)
    assert policy.joint_group([0, 50], 10, (1,), free_pages=[2, 1], **kwargs) == (0,)
    assert policy.joint_group([0, 50], 10, (1,), free_pages=[1, 2], **kwargs) == (1,)
    assert not policy.joint_group(
        [0, 50], 10, (2,), free_pages=[2, 2], required=True, **kwargs
    )


def test_new_request_can_choose_local_owner_before_binding():
    from vllm.v1.head_tp_admission import JointRouter, RankWork, RequestPlacement

    policy = LoadAdmission({}, 1024)
    router = JointRouter(2, client=0, max_packed_requests=2)
    router.observe(0, 1, RankWork(1_740_061, 0, (), 74, 1802, block_size=1280))
    router.observe(1, 1, RankWork(216_561, 0, (), 1218, 1802, block_size=1280))
    params = dict(
        owner_order=(0, 1),
        layouts=(),
        forced=(),
        token_budget=996_462,
        block_size=1280,
        required=False,
    )
    assert router.place_request(policy, 995_596, (1, 2), pinned=None, **params) == (
        RequestPlacement((1,), (), (779,), "local")
    )
    assert router.place_request(policy, 995_596, (1, 2), pinned=0, **params) == (
        RequestPlacement((0,), (), (779,), "wait_for_pages")
    )

    router.observe(1, 2, RankWork(216_561, 0, (), 300, 1802, block_size=1280))
    assert router.place_request(policy, 995_596, (1, 2), pinned=None, **params) == (
        RequestPlacement((1,), (), (779,), "wait_for_pages")
    )


def test_stale_drop_cannot_release_a_reused_slot():
    from vllm.v1.head_tp_layout import LayoutChange, LayoutVersions

    versions = LayoutVersions()
    pack = LayoutChange("pack", 0, "first", 1, (2,), (), 0, (0, 1), (), 0)
    drop = replace(pack, action="drop")
    new = replace(pack, request_id="second", generation=2)
    for change in (pack, drop, new):
        versions.check(change)
        versions.acknowledge(change)
    with pytest.raises(RuntimeError, match="generation"):
        versions.check(drop)
    versions.check(replace(new, action="drop"))


def test_joint_equal_peak_keeps_native_queue_order_for_local_candidate():
    policy = LoadAdmission({}, 1024)
    assert policy.joint_group(
        [100, 10, 0],
        5,
        (1,),
        pinned=None,
        owner_order=(1, 2, 0),
        available=[True] * 3,
        free_pages=[10] * 3,
        capacity=[10] * 3,
        token_budget=10,
        block_size=256,
    ) == (1,)


def test_joint_local_candidate_uses_native_order_even_with_different_kv_load():
    policy = LoadAdmission({}, 1024)
    assert policy.joint_group(
        [100, 0],
        10,
        (1,),
        pinned=None,
        owner_order=(0, 1),
        available=[False, True],
        free_pages=[10, 10],
        capacity=[10, 10],
        token_budget=10,
        block_size=256,
    ) == (0,)


def test_unequal_group_keeps_native_owner_when_both_orientations_fit():
    policy = LoadAdmission({}, 1024)
    params = dict(
        layouts=(),
        forced=(1, 3),
        pinned=None,
        owner_order=(1, 0),
        available=[True, True],
        capacity=[-1, -1],
        token_budget=1025,
        block_size=256,
        required=True,
    )
    assert policy.head_placement(
        [100_000, 0], 200_000, (2,), free_pages=[4, 4], **params
    ) == ((1, 0), (1, 3))
    assert policy.head_placement(
        [100_000, 0], 200_000, (2,), free_pages=[2, 4], **params
    ) == ((0, 1), (1, 3))


def test_unequal_head_cost_and_capacity():
    from vllm.v1.head_tp_admission import shard_pages

    policy = LoadAdmission({"split_overhead_us": 0}, 1024)
    params = dict(
        layouts=((1, 3), (3, 1)),
        forced=(),
        pinned=0,
        owner_order=[0, 1],
        available=[True, True],
        capacity=[-1, -1],
        token_budget=1025,
        free_pages=[2, 4],
        block_size=256,
    )
    assert shard_pages(1025, 256, (1, 3)) == (2, 4)
    assert policy.head_placement([100000, 0], 200000, (1, 2), **params) == (
        (0, 1),
        (1, 3),
    )
    calibrated = LoadAdmission(
        {"split_overhead_us": 0, "kv_tokens_per_us": 1, "asymmetric_extra_us": 51000},
        1024,
    )
    enough_pages = dict(params, free_pages=[4, 4])
    assert calibrated.head_placement([100000, 0], 200000, (2,), **enough_pages) == (
        (0, 1),
        (),
    )
    params.update(forced=(3, 1))
    assert policy.head_placement([0, 0], 100, (2,), required=True, **params) == ((), ())
    params.update(free_pages=[4, 2])
    assert policy.head_placement([0, 0], 100, (2,), required=True, **params) == (
        (0, 1),
        (3, 1),
    )
    params.update(free_pages=[4, 4], forced=())
    assert policy.head_placement([0, 0], 100, (2,), **params) == ((0, 1), ())


def test_unequal_ledger_transfers_demand_and_pages():
    from vllm.v1.head_tp_admission import JointRouter, RankWork

    router = JointRouter(2, client=1)
    for r in (0, 1):
        router.observe(r, 1, RankWork(0, 0, (), 10, 10))
    t = router.reserve("x", (1, 0), 1000, (2, 4), (1, 3))
    assert router.view() == ([750, 250], [False, False], [6, 8])
    router.observe(0, 2, RankWork(0, 0, (), 6, 10))
    router.observe(1, 2, RankWork(0, 1000, (1, 0), 8, 10, ((1, t),), (1, 3)))
    assert router.view() == ([750, 250], [False, False], [6, 8])
    assert not router.pending


def test_head_split_validation():
    from vllm.v1.head_tp_admission import configured_head_splits

    assert configured_head_splits({"head_splits": [[1, 3], [3, 1]]}, 4, (2, 4)) == (
        (1, 3),
        (3, 1),
    )
    for pair in ([0, 4], [1, 2], [True, 3], [1, 2, 1]):
        with pytest.raises(ValueError):
            configured_head_splits({"head_splits": [pair]}, 4, (2, 4))


def test_shard_block_table_preserves_heads_at_fragmented_page_boundaries():
    import torch

    from vllm.v1.worker.gpu.head_tp_group import shard_block_table

    ids = torch.tensor([8, 3, 11, 2, 7], dtype=torch.int32)
    h = torch.arange(4, dtype=torch.int32)
    for heads in (1, 2, 3):
        for physical in (ids[:1], ids[:2], ids):
            table = shard_block_table(physical, h, heads)
            used = table.flatten()
            assert table.shape == (len(physical) * 4 // heads, heads)
            assert used.unique().numel() == used.numel()
            assert torch.isin(used // 4, physical).all()
            if heads == 2:
                expected = (
                    physical[:, None, None] * 4 + h[:2][None, :, None] + 2 * h[:2]
                ).reshape(-1, 2)
                assert torch.equal(table, expected)
    assert shard_block_table(ids[:3], h, 3).tolist() == [
        [32, 12, 44],
        [33, 13, 45],
        [34, 14, 46],
        [35, 15, 47],
    ]


def test_unequal_group_selection_matches_feasible_head_assignments():
    from itertools import permutations
    from random import Random

    from vllm.v1.head_tp_admission import shard_pages

    rng = Random(1203)
    policy = LoadAdmission({"kv_tokens_per_us": 1, "split_overhead_us": 20}, 1024)
    for _ in range(200):
        world, length, budget, block = 4, 1000, 1480, 256
        loads = [rng.randrange(2000) for _ in range(world)]
        free = [rng.randrange(8) for _ in range(world)]
        available = [rng.randrange(3) != 0 for _ in range(world)]
        pinned = rng.choice([None, 0, 2])
        layout = policy.head_placement(
            loads,
            length,
            (1, 2, 4),
            layouts=((1, 3), (3, 1)),
            forced=(),
            pinned=pinned,
            owner_order=range(world),
            available=available,
            free_pages=free,
            capacity=[-1] * world,
            token_budget=budget,
            block_size=block,
        )

        def score(group, counts, loads, length):
            predicted = loads.copy()
            for rank, heads in zip(group, counts):
                predicted[rank] += length * heads / 4
            return max(predicted) + 20 * (len(group) - 1)

        feasible = {}
        for counts in ((4,), (2, 2), (1, 3), (3, 1), (1, 1, 1, 1)):
            for group in permutations(range(world), len(counts)):
                if pinned is not None and group[0] != pinned:
                    continue
                if len(group) > 1 and not all(available[r] for r in group):
                    continue
                if all(
                    free[r] >= p
                    for r, p in zip(group, shard_pages(budget, block, counts))
                ):
                    key = (
                        () if len(group) == 1 else tuple(sorted(group)),
                        len(set(counts)) > 1,
                    )
                    ranked = (group[0], score(group, counts, loads, length))
                    feasible[key] = min(feasible.get(key, ranked), ranked)
        group, counts = layout
        if feasible:
            assert score(
                group, counts or (4 // len(group),) * len(group), loads, length
            ) == min(cost for _, cost in feasible.values())
        else:
            assert not group


def test_multiple_leases_report_actual_shards_and_remaining_slots():
    from vllm.v1.head_tp_admission import JointRouter, RankWork

    router = JointRouter(4, client=0, max_packed_requests=2)
    report = RankWork(0, 100, (0, 1), 10, 20, (), (1, 3), ((200, (0, 2), (2, 2)),))
    router.observe(0, 1, report)
    loads, available, _ = router.view()
    assert loads == [125, 75, 100, 0]
    assert available == [False, True, True, True]
    router.reserve("incoming", (1, 2), 40, 1)
    assert router.view()[1] == [False, False, False, True]
    router.release("incoming")
    assert router.view()[1] == available


def test_fixed_stride_and_prefix_sum_packed_rows():
    from vllm.v1.worker.gpu.head_tp_batch import (
        RequestShard,
        uniform_row_offsets,
        variable_row_offsets,
    )

    shards = [
        (1, RequestShard("A", (0, 1), (1, 3), None)),
        (3, RequestShard("B", (0, 1), (3, 1), None)),
    ]
    assert variable_row_offsets(shards, 2) == {
        (1, 0): 0,
        (1, 1): 0,
        (3, 0): 1,
        (3, 1): 3,
    }
    even = [
        (1, RequestShard("A", (0, 1, 2, 3), (1, 1, 1, 1), None)),
        (3, RequestShard("B", (2, 0), (2, 2), None)),
    ]
    assert uniform_row_offsets(even, 4, 2)[3, 2] == 2
    assert uniform_row_offsets(even, 4, 2)[3, 0] == 2
    assert variable_row_offsets(even, 4)[3, 0] == 1
