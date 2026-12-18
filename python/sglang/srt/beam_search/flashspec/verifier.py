# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Certified Top-K speculative beam verifiers (L=3 Theorem 3.1 & L=4 non-truncating).

Because every next-token log-probability satisfies log p(t | h) <= 0, the
cumulative log-probability of any prefix is a strict mathematical upper bound on
all leaves beneath it. Any unexpanded prefix whose score does not exceed
(tau_K - delta) is provably unable to beat the K-th best certified leaf (up to
slack delta >= 0). When delta == 0 and no unexpanded prefixes exceed tau_K, the
returned Top-K matches exact width-B serial beam search.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction

import torch


@dataclass(frozen=True)
class L3VerifyResult:
    """Certificate outcome for an L=3 [D1 | D2] speculative pass."""

    certified: bool
    tau_k: float
    missing_d1_roots: list[
        int
    ]  # root indices in [n1, beam_width) exceeding tau_k - delta
    missing_d2_pairs: list[int]  # indices into beam_pairs exceeding tau_k - delta
    top_leaf_scores: torch.Tensor  # [<= k] float32 sorted descending
    top_leaf_indices: torch.Tensor  # [<= k] int64 indices into evaluated leaves


def verify_l3_exact(
    *,
    unexpanded_root_scores: torch.Tensor,  # [num_unexpanded_roots] float32 (roots [n1..B))
    unexpanded_root_indices: torch.Tensor,  # [num_unexpanded_roots] int64
    beam_pair_scores: torch.Tensor,  # [num_beam_pairs] float32 exact S_1(a, b) for top-B pairs
    beam_pair_drafted: torch.Tensor,  # [num_beam_pairs] bool: True if D2 was evaluated
    evaluated_leaf_scores: torch.Tensor,  # [num_leaves] float32 exact S_2(a, b, c) for drafted beam pairs
    k: int,
    delta: float = 0.0,
) -> L3VerifyResult:
    """Theorem 3.1 certificate for L=3 SID beam search.

    All inputs are exact scores under the target model (log-probs <= 0).
    """
    finite_mask = torch.isfinite(evaluated_leaf_scores)
    finite_idx = torch.nonzero(finite_mask, as_tuple=False).squeeze(-1)
    finite_scores = evaluated_leaf_scores[finite_idx]
    num_valid = int(finite_scores.numel())

    if num_valid == 0:
        tau_k = float("-inf")
        top_scores = finite_scores
        top_idx = finite_idx
    else:
        take = min(k, num_valid)
        top_scores, local_idx = torch.topk(
            finite_scores, take, largest=True, sorted=True
        )
        top_idx = finite_idx[local_idx]
        tau_k = float(top_scores[-1].item()) if num_valid >= k else float("-inf")

    threshold = tau_k - float(delta)

    # 1) Unexpanded roots in [n1, B) whose upper bound S_0(a) > threshold.
    if unexpanded_root_scores.numel() > 0:
        d1_mask = torch.isfinite(unexpanded_root_scores) & (
            unexpanded_root_scores > threshold
        )
        missing_d1 = unexpanded_root_indices[d1_mask].tolist()
    else:
        missing_d1 = []

    # 2) Undrafted beam pairs (a, b) in top-B whose upper bound S_1(a, b) > threshold.
    if beam_pair_scores.numel() > 0:
        d2_mask = (
            (~beam_pair_drafted)
            & torch.isfinite(beam_pair_scores)
            & (beam_pair_scores > threshold)
        )
        missing_d2 = torch.nonzero(d2_mask, as_tuple=False).squeeze(-1).tolist()
    else:
        missing_d2 = []

    certified = (len(missing_d1) == 0) and (len(missing_d2) == 0)
    return L3VerifyResult(
        certified=certified,
        tau_k=tau_k,
        missing_d1_roots=missing_d1,
        missing_d2_pairs=missing_d2,
        top_leaf_scores=top_scores,
        top_leaf_indices=top_idx,
    )


@dataclass(frozen=True)
class L4VerifyResult:
    """Non-truncating 3-depth certificate for L=4 [D1 | D2 | D3] speculative trees."""

    certified: bool
    tau_k: float
    missing_d1_roots: list[int]
    missing_d2_pairs: list[int]
    missing_d3_triples: list[int]
    top_leaf_scores: torch.Tensor
    top_leaf_indices: torch.Tensor


def verify_l4_exact(
    *,
    unexpanded_root_scores: torch.Tensor,
    unexpanded_root_indices: torch.Tensor,
    beam_d2_scores: torch.Tensor,
    beam_d2_drafted: torch.Tensor,
    beam_d3_scores: torch.Tensor,
    beam_d3_drafted: torch.Tensor,
    evaluated_leaf_scores: torch.Tensor,
    k: int,
    delta: float = 0.0,
) -> L4VerifyResult:
    """Non-truncating exact Top-K verifier for L=4 SIDs.

    Checks upper bounds at ALL three internal depths (D1 roots, D2 pairs, D3
    triples) against the K-th best certified depth-4 leaf score.
    """
    finite_mask = torch.isfinite(evaluated_leaf_scores)
    finite_idx = torch.nonzero(finite_mask, as_tuple=False).squeeze(-1)
    finite_scores = evaluated_leaf_scores[finite_idx]
    num_valid = int(finite_scores.numel())

    if num_valid == 0:
        tau_k = float("-inf")
        top_scores = finite_scores
        top_idx = finite_idx
    else:
        take = min(k, num_valid)
        top_scores, local_idx = torch.topk(
            finite_scores, take, largest=True, sorted=True
        )
        top_idx = finite_idx[local_idx]
        tau_k = float(top_scores[-1].item()) if num_valid >= k else float("-inf")

    threshold = tau_k - float(delta)

    missing_d1 = (
        unexpanded_root_indices[
            torch.isfinite(unexpanded_root_scores)
            & (unexpanded_root_scores > threshold)
        ].tolist()
        if unexpanded_root_scores.numel() > 0
        else []
    )
    missing_d2 = (
        torch.nonzero(
            (~beam_d2_drafted)
            & torch.isfinite(beam_d2_scores)
            & (beam_d2_scores > threshold),
            as_tuple=False,
        )
        .squeeze(-1)
        .tolist()
        if beam_d2_scores.numel() > 0
        else []
    )
    missing_d3 = (
        torch.nonzero(
            (~beam_d3_drafted)
            & torch.isfinite(beam_d3_scores)
            & (beam_d3_scores > threshold),
            as_tuple=False,
        )
        .squeeze(-1)
        .tolist()
        if beam_d3_scores.numel() > 0
        else []
    )
    return L4VerifyResult(
        certified=(
            len(missing_d1) == 0 and len(missing_d2) == 0 and len(missing_d3) == 0
        ),
        tau_k=tau_k,
        missing_d1_roots=missing_d1,
        missing_d2_pairs=missing_d2,
        missing_d3_triples=missing_d3,
        top_leaf_scores=top_scores,
        top_leaf_indices=top_idx,
    )


def verify_l3_exact_rational(
    root_logprobs: Mapping[int, Fraction],
    d1_logprobs: Mapping[tuple[int, int], Fraction],
    d2_logprobs: Mapping[tuple[int, int, int], Fraction],
    *,
    expanded_roots: Sequence[int],
    drafted_pairs: Sequence[tuple[int, int]],
    beam_width: int,
    k: int,
    delta: Fraction = Fraction(0),
) -> tuple[
    bool, list[int], list[tuple[int, int]], list[tuple[tuple[int, int, int], Fraction]]
]:
    """Exact rational-arithmetic auditor for Theorem 3.1 (zero FP rounding error)."""
    # Exact width-B root frontier
    ordered_roots = sorted(root_logprobs.items(), key=lambda kv: (-kv[1], kv[0]))[
        :beam_width
    ]
    expanded_set = set(expanded_roots)
    unexpanded_roots = [(r, s) for r, s in ordered_roots if r not in expanded_set]

    # Exact width-B pair frontier among expanded roots
    cand_pairs = [
        ((a, b), root_logprobs[a] + lp)
        for (a, b), lp in d1_logprobs.items()
        if a in expanded_set
    ]
    cand_pairs.sort(key=lambda kv: (-kv[1], kv[0]))
    beam_pairs = cand_pairs[:beam_width]
    beam_pair_scores = dict(beam_pairs)
    drafted_set = set(drafted_pairs)

    # Certified leaves from drafted beam pairs
    leaves: list[tuple[tuple[int, int, int], Fraction]] = []
    for (a, b, c), lp in d2_logprobs.items():
        if (a, b) in drafted_set and (a, b) in beam_pair_scores:
            leaves.append(((a, b, c), beam_pair_scores[(a, b)] + lp))
    leaves.sort(key=lambda kv: (-kv[1], kv[0]))

    if len(leaves) < k:
        missing_d1 = [r for r, _ in unexpanded_roots]
        missing_d2 = [p for p, _ in beam_pairs if p not in drafted_set]
        return (
            (len(missing_d1) == 0 and len(missing_d2) == 0),
            missing_d1,
            missing_d2,
            leaves,
        )

    tau_k = leaves[k - 1][1]
    thresh = tau_k - delta
    missing_d1 = [r for r, s in unexpanded_roots if s > thresh]
    missing_d2 = [p for p, s in beam_pairs if p not in drafted_set and s > thresh]
    return (
        (len(missing_d1) == 0 and len(missing_d2) == 0),
        missing_d1,
        missing_d2,
        leaves[:k],
    )


def verify_l4_exact_rational(
    root_logprobs: Mapping[int, Fraction],
    d1_logprobs: Mapping[tuple[int, int], Fraction],
    d2_logprobs: Mapping[tuple[int, int, int], Fraction],
    d3_logprobs: Mapping[tuple[int, int, int, int], Fraction],
    *,
    expanded_roots: Sequence[int],
    drafted_d2: Sequence[tuple[int, int]],
    drafted_d3: Sequence[tuple[int, int, int]],
    beam_width: int,
    k: int,
    delta: Fraction = Fraction(0),
) -> tuple[
    bool,
    list[int],
    list[tuple[int, int]],
    list[tuple[int, int, int]],
    list[tuple[tuple[int, int, int, int], Fraction]],
]:
    """Exact rational-arithmetic auditor for L=4 non-truncating certificate."""
    ordered_roots = sorted(root_logprobs.items(), key=lambda kv: (-kv[1], kv[0]))[
        :beam_width
    ]
    expanded_set = set(expanded_roots)
    unexpanded_roots = [(r, s) for r, s in ordered_roots if r not in expanded_set]

    cand_d2 = [
        ((a, b), root_logprobs[a] + lp)
        for (a, b), lp in d1_logprobs.items()
        if a in expanded_set
    ]
    cand_d2.sort(key=lambda kv: (-kv[1], kv[0]))
    beam_d2 = cand_d2[:beam_width]
    beam_d2_scores = dict(beam_d2)
    drafted_d2_set = set(drafted_d2)

    cand_d3 = [
        ((a, b, c), beam_d2_scores[(a, b)] + lp)
        for (a, b, c), lp in d2_logprobs.items()
        if (a, b) in drafted_d2_set and (a, b) in beam_d2_scores
    ]
    cand_d3.sort(key=lambda kv: (-kv[1], kv[0]))
    beam_d3 = cand_d3[:beam_width]
    beam_d3_scores = dict(beam_d3)
    drafted_d3_set = set(drafted_d3)

    leaves = [
        ((a, b, c, d), beam_d3_scores[(a, b, c)] + lp)
        for (a, b, c, d), lp in d3_logprobs.items()
        if (a, b, c) in drafted_d3_set and (a, b, c) in beam_d3_scores
    ]
    leaves.sort(key=lambda kv: (-kv[1], kv[0]))

    if len(leaves) < k:
        missing_d1 = [r for r, _ in unexpanded_roots]
        missing_d2 = [p for p, _ in beam_d2 if p not in drafted_d2_set]
        missing_d3 = [t for t, _ in beam_d3 if t not in drafted_d3_set]
        return (
            not (missing_d1 or missing_d2 or missing_d3),
            missing_d1,
            missing_d2,
            missing_d3,
            leaves,
        )

    tau_k = leaves[k - 1][1]
    thresh = tau_k - delta
    missing_d1 = [r for r, s in unexpanded_roots if s > thresh]
    missing_d2 = [p for p, s in beam_d2 if p not in drafted_d2_set and s > thresh]
    missing_d3 = [t for t, s in beam_d3 if t not in drafted_d3_set and s > thresh]
    return (
        not (missing_d1 or missing_d2 or missing_d3),
        missing_d1,
        missing_d2,
        missing_d3,
        leaves[:k],
    )
