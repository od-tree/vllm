# SPDX-License-Identifier: Apache-2.0
"""Layout commands shared by the request-level TP coordinator and worker."""

from dataclasses import dataclass
from typing import Literal

LayoutAction = Literal["pack", "grow", "drop", "unpack"]


@dataclass(frozen=True)
class LayoutChange:
    action: LayoutAction
    owner: int
    request_id: str
    generation: int
    packed: tuple[int, ...]
    dense: tuple[int, ...]
    position: int
    members: tuple[int, ...]
    head_counts: tuple[int, ...]
    slot: int | None
    grown_pages: int = 0

    @property
    def key(self) -> int:
        return self.owner if self.slot is None else self.slot

    @property
    def new_packed_blocks(self) -> tuple[int, ...]:
        """Physical blocks acquired for this transition, before any KV writes."""
        if self.action == "pack":
            return self.packed
        if self.action == "grow" and self.grown_pages:
            return self.packed[-self.grown_pages :]
        return ()


class LayoutVersions:
    """Check mutations before calling a backend that may enter collectives."""

    def __init__(self) -> None:
        self._slots: dict[int, tuple[int, str | None]] = {}

    def check(self, change: LayoutChange) -> None:
        generation, active = self._slots.get(change.key, (0, None))
        if change.action == "pack":
            valid = active is None and change.generation > generation
        else:
            valid = active == change.request_id and change.generation == generation
        if not valid:
            raise RuntimeError(
                f"Request-level TP {change.action} for {change.request_id!r} has "
                f"stale or conflicting generation {change.generation} in slot "
                f"{change.key} (generation {generation}, request {active!r})"
            )

    def acknowledge(self, change: LayoutChange) -> None:
        active = None if change.action in ("drop", "unpack") else change.request_id
        self._slots[change.key] = (change.generation, active)
