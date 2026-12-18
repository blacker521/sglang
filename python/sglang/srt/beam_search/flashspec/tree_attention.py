# Copyright 2026 SGLang Team
# SPDX-License-Identifier: Apache-2.0
"""Pack the private suffix of each tree row as a list of ancestor KV slots."""

from __future__ import annotations

import torch


def build_tree_suffix_layout(
    *,
    d1_slots: torch.Tensor,
    d2_slots: torch.Tensor | None,
    d2_parent_slots: torch.Tensor | None,
    d3_slots: torch.Tensor | None = None,
    d3_parent_d1_slots: torch.Tensor | None = None,
    d3_parent_d2_slots: torch.Tensor | None = None,
    pad_slots: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build CSR (indptr, indices) for mixed-depth [D1 | D2 | D3 | pad] suffix slots."""
    device = d1_slots.device
    idx_parts: list[torch.Tensor] = []
    len_parts: list[torch.Tensor] = []

    n1 = int(d1_slots.numel())
    if n1 > 0:
        idx_parts.append(d1_slots.to(torch.int32))
        len_parts.append(torch.ones(n1, dtype=torch.int32, device=device))

    if d2_slots is not None and d2_slots.numel() > 0:
        assert d2_parent_slots is not None
        n2 = int(d2_slots.numel())
        idx_parts.append(
            torch.stack(
                [d2_parent_slots.to(torch.int32), d2_slots.to(torch.int32)], dim=1
            ).reshape(-1)
        )
        len_parts.append(torch.full((n2,), 2, dtype=torch.int32, device=device))

    if d3_slots is not None and d3_slots.numel() > 0:
        assert d3_parent_d1_slots is not None and d3_parent_d2_slots is not None
        n3 = int(d3_slots.numel())
        idx_parts.append(
            torch.stack(
                [
                    d3_parent_d1_slots.to(torch.int32),
                    d3_parent_d2_slots.to(torch.int32),
                    d3_slots.to(torch.int32),
                ],
                dim=1,
            ).reshape(-1)
        )
        len_parts.append(torch.full((n3,), 3, dtype=torch.int32, device=device))

    if pad_slots is not None and pad_slots.numel() > 0:
        npad = int(pad_slots.numel())
        idx_parts.append(pad_slots.to(torch.int32))
        len_parts.append(torch.ones(npad, dtype=torch.int32, device=device))

    lens = (
        torch.cat(len_parts)
        if len_parts
        else torch.empty(0, dtype=torch.int32, device=device)
    )
    indptr = torch.zeros(lens.numel() + 1, dtype=torch.int32, device=device)
    if lens.numel() > 0:
        torch.cumsum(lens, dim=0, out=indptr[1:])
    indices = (
        torch.cat(idx_parts).contiguous()
        if idx_parts
        else torch.empty(0, dtype=torch.int32, device=device)
    )
    return indptr, indices
