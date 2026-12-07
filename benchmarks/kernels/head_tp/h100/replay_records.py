# SPDX-License-Identifier: Apache-2.0
"""Common input, budget, and quantile rules for frozen replay analysis."""

import json
import math
from collections.abc import Iterable, Iterator
from itertools import chain
from pathlib import Path
from typing import Any

IDENTITY_FIELDS = ("n", "generated", "prompt_sha256")
FROZEN_FIELDS = ("n", "generated", "arrival_s", "prompt_sha256")


def iter_records(path: Path) -> Iterator[dict[str, Any]]:
    with path.open() as stream:
        first = next((line for line in stream if line.strip()), "")
        if not first:
            return
        if first.lstrip().startswith("["):
            records = json.loads(first + stream.read())
        else:
            records = (
                json.loads(line) for line in chain((first,), stream) if line.strip()
            )
        for row in records:
            if not isinstance(row, dict):
                raise ValueError(f"{path}: expected a replay record object")
            yield row


def read_index(path: Path) -> dict[int, dict[str, Any]]:
    result = {}
    for row in iter_records(path):
        index = row["row"]
        if index in result:
            raise ValueError(f"{path}: duplicate row {index}")
        result[index] = row
    return result


def check_match(
    actual: dict[str, Any],
    frozen: dict[str, Any],
    fields: Iterable[str] = FROZEN_FIELDS,
) -> None:
    for field in fields:
        if actual[field] != frozen[field]:
            raise ValueError(f"Frozen input mismatch at row {actual['row']} ({field})")


def nearest_rank(values: Iterable[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered or not 0 < fraction <= 1:
        raise ValueError("A quantile requires samples and a fraction in (0, 1]")
    return ordered[math.ceil(fraction * len(ordered)) - 1]


def context_scans(prompt: int, generated: int) -> int:
    """Logical full-attention history reads in a synthetic decode replay."""
    return prompt * generated + generated * (generated - 1) // 2
