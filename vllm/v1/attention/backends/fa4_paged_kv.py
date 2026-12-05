# SPDX-License-Identifier: Apache-2.0
"""Page-table conversion for FlashAttention's single-head KV views."""

import torch

from vllm.utils.math_utils import cdiv


def expand_head_pages(
    table: torch.Tensor,
    offsets: torch.Tensor,
    length: int,
    page_size: int,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Map single-head physical pages to a compact kernel block table."""
    if out is None:
        # Materialize a compact table for eager mixed/prefill calls.
        table = (table[..., None] * offsets.numel() + offsets).flatten(-2)
        return table[..., : cdiv(length, page_size)].contiguous()
    torch.add(
        offsets,
        table.unsqueeze(-1),
        alpha=offsets.numel(),
        out=out.unflatten(-1, (table.shape[-1], -1)),
    )
    return out
