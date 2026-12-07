# SPDX-License-Identifier: Apache-2.0
"""Startup configuration for request-level TP."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isfinite
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from vllm.config import ParallelConfig

AdmissionMode = Literal["longest", "local", "load"]
TilePolicy = Literal["minimax", "one", "work"]
RoutingPolicy = Literal[
    "joint", "owner_first", "weighted_owner_first", "legacy_owner_first", "shadow"
]


def _positive_int(options: Mapping[str, Any], name: str, default: int) -> int:
    value = options.get(name, default)
    if type(value) is not int or value < 1:
        raise ValueError(f"head_tp.{name} must be a positive integer")
    return value


@dataclass(frozen=True)
class AdmissionCosts:
    """Per-full-attention-layer estimates from the initial H100 BF16 model."""

    routing: RoutingPolicy = "joint"
    route_reservations: bool = True
    kv_tokens_per_us: float = 1400
    split_overhead_us: float = 32
    asymmetric_extra_us: float = 0
    migration_gbps: float = 8
    return_fraction: float = 0.0
    horizon: int = 64
    min_context: int = 0

    @classmethod
    def from_options(cls, options: Mapping[str, Any]) -> "AdmissionCosts":
        defaults = cls()
        return cls(
            routing=options.get("routing", defaults.routing),
            route_reservations=options.get(
                "route_reservations", defaults.route_reservations
            ),
            kv_tokens_per_us=float(
                options.get("kv_tokens_per_us", defaults.kv_tokens_per_us)
            ),
            split_overhead_us=float(
                options.get("split_overhead_us", defaults.split_overhead_us)
            ),
            asymmetric_extra_us=float(
                options.get("asymmetric_extra_us", defaults.asymmetric_extra_us)
            ),
            migration_gbps=float(
                options.get("migration_gbps", defaults.migration_gbps)
            ),
            return_fraction=float(
                options.get("return_fraction", defaults.return_fraction)
            ),
            horizon=int(options.get("horizon", defaults.horizon)),
            min_context=int(options.get("min_context", defaults.min_context)),
        )

    def __post_init__(self) -> None:
        if self.routing not in (
            "owner_first",
            "weighted_owner_first",
            "legacy_owner_first",
            "shadow",
            "joint",
        ):
            raise ValueError("unknown head_tp.routing policy")
        if type(self.route_reservations) is not bool:
            raise ValueError("head_tp.route_reservations must be a boolean")
        if not (
            isfinite(self.kv_tokens_per_us)
            and self.kv_tokens_per_us > 0
            and isfinite(self.migration_gbps)
            and self.migration_gbps > 0
            and isfinite(self.split_overhead_us)
            and self.split_overhead_us >= 0
            and isfinite(self.asymmetric_extra_us)
            and self.asymmetric_extra_us >= 0
            and 0 <= self.return_fraction <= 1
            and self.horizon >= 1
            and self.min_context >= 0
        ):
            raise ValueError("Invalid head_tp load admission cost parameters")


@dataclass(frozen=True)
class HeadTPConfig:
    admission: AdmissionMode
    costs: AdmissionCosts
    tile: TilePolicy
    max_context: int | None
    max_splits: int
    max_packed_requests: int
    decode_plan_window: int
    decode_quantum_steps: int
    decode_quantum_ms: float
    tp_sizes: tuple[int, ...] | None
    head_splits: tuple[tuple[int, ...], ...]
    auto_head_split: bool
    policy_class: str | None
    load_report_interval_s: float
    custom_policy_options: dict[str, Any] = field(repr=False, compare=False)

    @classmethod
    def from_options(cls, options: dict[str, Any], dp_size: int) -> "HeadTPConfig":
        default_admission = "load" if dp_size > 2 else "longest"
        admission = options.get("admission", default_admission)
        if admission not in ("load", "local", "longest"):
            raise ValueError("head_tp.admission must be load, local or longest")
        tile = options.get("tile", "work" if admission == "load" else "minimax")
        if tile not in ("minimax", "one", "work"):
            raise ValueError("head_tp.tile must be minimax, one or work")
        context = int(options["max_context"]) if "max_context" in options else None
        if context is not None and context < 1:
            raise ValueError("head_tp.max_context must be positive")
        splits = int(options.get("max_splits", 64 if admission == "load" else 8))
        if not 1 <= splits <= 128:
            raise ValueError("head_tp.max_splits must be in [1,128]")
        widths = options.get("tp_sizes")
        if widths is not None and (
            not isinstance(widths, (list, tuple))
            or not widths
            or any(type(w) is not int or w < 2 for w in widths)
        ):
            raise ValueError(
                "head_tp.tp_sizes must contain integer widths of at least 2"
            )
        layouts = options.get("head_splits", ())
        if not isinstance(layouts, (list, tuple)) or any(
            not isinstance(counts, (list, tuple))
            or len(counts) != 2
            or any(type(n) is not int or n < 1 for n in counts)
            for counts in layouts
        ):
            raise ValueError("head_tp.head_splits must be a list of head-count pairs")
        auto = options.get("auto_head_split", False)
        if type(auto) is not bool or (auto and not any(a != b for a, b in layouts)):
            raise ValueError("auto_head_split requires configured unequal head_splits")
        report_interval = float(options.get("load_report_interval_ms", 100))
        if not isfinite(report_interval) or report_interval <= 0:
            raise ValueError(
                "head_tp.load_report_interval_ms must be finite and positive"
            )
        quantum_steps = _positive_int(options, "decode_quantum_steps", 1)
        if quantum_steps > 16:
            raise ValueError("head_tp.decode_quantum_steps must be in [1,16]")
        quantum_ms = float(options.get("decode_quantum_ms", 50))
        if not isfinite(quantum_ms) or quantum_ms <= 0:
            raise ValueError("head_tp.decode_quantum_ms must be finite and positive")
        return cls(
            admission=admission,
            costs=AdmissionCosts.from_options(options),
            tile=tile,
            max_context=context,
            max_splits=splits,
            max_packed_requests=_positive_int(options, "max_packed_requests", 1),
            decode_plan_window=_positive_int(options, "decode_plan_window", 1),
            decode_quantum_steps=quantum_steps,
            decode_quantum_ms=quantum_ms,
            tp_sizes=tuple(widths) if widths is not None else None,
            head_splits=tuple(tuple(counts) for counts in layouts),
            auto_head_split=auto,
            policy_class=options.get("policy_class"),
            load_report_interval_s=report_interval / 1000,
            custom_policy_options=(
                {"admission": "load", **options} if dp_size > 2 else dict(options)
            ),
        )

    def context_limit(self, max_model_len: int) -> int:
        return (
            max_model_len
            if self.max_context is None
            else min(max_model_len, self.max_context)
        )

    def allows_frontend(self, parallel: "ParallelConfig") -> bool:
        return (
            self.admission == "load"
            and parallel.data_parallel_size >= 2
            and not parallel.data_parallel_external_lb
            and not parallel.data_parallel_hybrid_lb
            and not parallel.enable_elastic_ep
        )
