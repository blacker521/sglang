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

"""Dual-threshold width speculation for three-token catalog beams."""

from collections.abc import Callable
from dataclasses import dataclass

import torch

from sglang.srt.beam_search.joint_select import FinalSelect, select_final_topk

Candidates = tuple[torch.Tensor, torch.Tensor]


@dataclass
class DualWiSPCandidates:
    middle_parents: torch.Tensor
    middle_scores: torch.Tensor
    prefixes: torch.Tensor
    final_tokens: torch.Tensor
    final_scores: torch.Tensor
    final_select_width: int
    final_selection: FinalSelect | None = None


def _has_topk_ties(scores: torch.Tensor, ranked: torch.Tensor) -> torch.Tensor:
    return (ranked[:-1] == ranked[1:]).any() | (
        (scores >= ranked[-1]).sum() > ranked.numel()
    )


def dual_wisp_candidates(
    roots: torch.Tensor,
    root_scores: torch.Tensor,
    width: int,
    candidate_width: int,
    num_return: int,
    score: Callable[[int, torch.Tensor, torch.Tensor], Candidates],
    score_mixed: (
        Callable[
            [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
            tuple[Candidates, Candidates],
        ]
        | None
    ) = None,
    *,
    stable_final_topk: bool = False,
    draft_width: int = 96,
) -> DualWiSPCandidates | None:
    """Score a spine, repair roots, then score surviving prefixes above Top-K.

    The scorer returns token IDs and local log probabilities, with invalid
    candidates at -inf. Root indices stay in the original beam order and also
    address the first-token KV for a second-token forward.
    """
    draft = min(draft_width, width // 2)
    full_width = num_return == width and score_mixed is not None
    device = roots.device
    indices = torch.arange(width, device=device)
    order = root_scores.argsort(descending=True)
    first_tokens = roots[:, None].expand(width, candidate_width).clone()
    first_scores = root_scores.new_full((width, candidate_width), -torch.inf)
    initial = order[:draft]
    tokens, scores = score(1, roots[initial, None], initial)
    first_tokens[initial] = tokens
    first_scores[initial] = scores
    joint = root_scores[:, None] + first_scores
    provisional = joint.flatten().topk(width)
    if not bool(torch.isfinite(provisional.values[draft - 1])):
        return None
    spine_flat = provisional.indices[:draft]
    spine_roots = spine_flat // candidate_width
    spine = torch.stack((roots[spine_roots], first_tokens.flatten()[spine_flat]), dim=1)
    remaining = order[draft:]
    root_bound = provisional.values[width - 1]
    if score_mixed is None:
        early_tokens, early_scores = score(2, spine, spine_roots)
        leaf_bound = (
            (provisional.values[:draft, None] + early_scores)
            .flatten()
            .topk(num_return)
            .values[-1]
        )
        root_bound = torch.maximum(root_bound, leaf_bound)

    # Unscored roots below the middle beam's cutoff cannot enter that beam.
    # Without a mixed forward we can also use the known terminal scores.
    repair_mask = root_scores[remaining] >= root_bound
    repair = remaining[repair_mask]
    if score_mixed is not None and repair.numel():
        (tokens, scores), (early_tokens, early_scores) = score_mixed(
            repair, spine, spine_roots, initial
        )
        first_tokens[repair] = tokens
        first_scores[repair] = scores
    elif repair.numel():
        tokens, scores = score(1, roots[repair, None], repair)
        first_tokens[repair] = tokens
        first_scores[repair] = scores
    elif score_mixed is not None:
        early_tokens, early_scores = score(2, spine, spine_roots)

    joint = root_scores[:, None] + first_scores
    selected = joint.flatten().topk(width)
    if (
        full_width
        and not stable_final_topk
        and repair.numel() < remaining.numel()
        and bool(_has_topk_ties(joint, selected.values))
    ):
        # A generic topk can reorder ties when below-cutoff values change.
        omitted = remaining[~repair_mask]
        first_tokens[omitted], first_scores[omitted] = score(
            1, roots[omitted, None], omitted
        )
        selected = (root_scores[:, None] + first_scores).flatten().topk(width)
    flat = selected.indices
    parent = flat // candidate_width
    prefixes = torch.stack((roots[parent], first_tokens.flatten()[flat]), dim=1)

    # Compare flattened candidate identities in the stock first-stage layout.
    matches = flat[:, None] == spine_flat[None, :]
    cached = matches.any(dim=1)
    slots = matches.to(torch.int32).argmax(dim=1)
    cached_scores = early_scores[slots].masked_fill(~cached[:, None], -torch.inf)
    cached_bound = (
        (selected.values[:, None] + cached_scores).flatten().topk(num_return).values[-1]
    )
    tail_mask = (~cached) & (selected.values >= cached_bound)
    tail = indices[tail_mask]
    final_tokens = early_tokens[slots]
    if tail.numel():
        tokens, scores = score(2, prefixes[tail], parent[tail])
        final_tokens[tail] = tokens
        cached_scores[tail] = scores

    if full_width:
        # Mixed repair already certified the native middle beam. Every omitted
        # terminal row lies strictly below the provisional Bth score, including
        # when the final Bth score is tied. Rank once in the native layout.
        final = select_final_topk(selected.values, cached_scores, final_tokens, width)
        if not stable_final_topk:
            pruned = ~(cached | tail_mask)
            if bool(
                pruned.any()
                & _has_topk_ties(
                    selected.values[:, None] + cached_scores, final.cum_logprobs
                )
            ):
                omitted = indices[pruned]
                final_tokens[omitted], cached_scores[omitted] = score(
                    2, prefixes[omitted], parent[omitted]
                )
                final = select_final_topk(
                    selected.values, cached_scores, final_tokens, width
                )
        if not bool(
            torch.isfinite(selected.values[-1])
            & torch.isfinite(final.cum_logprobs).all()
        ):
            return None
        return DualWiSPCandidates(
            parent, selected.values, prefixes, final_tokens, cached_scores, width, final
        )

    final_joint = (selected.values[:, None] + cached_scores).flatten()
    ranked = final_joint.topk(num_return + 1).values
    middle_uncertain = False
    if score_mixed is None:
        omitted_bound = (
            root_scores[remaining].masked_fill(repair_mask, -torch.inf).amax()
        )
        boundary = joint.flatten().topk(width + 1).values
        cutoff = ranked[num_return - 1]
        middle_uncertain = (cutoff <= omitted_bound) | (
            (boundary[-2] == boundary[-1]) & (boundary[-1] >= cutoff)
        )
    terminal_tie = (ranked[:num_return] == ranked[1:]).any()
    select_width = num_return
    if stable_final_topk and score_mixed is not None:
        # The profiled CUDA gather emits all scores above the Bth score in
        # input order, followed by a stable radix sort. With the K cutoff
        # certified, fewer than B candidates at that cutoff put all Top-K
        # candidates in the ordered part of the gather.
        terminal_tie &= (final_joint >= ranked[num_return - 1]).sum() >= width
        select_width = width

    # Certify the full terminal beam when native tie ordering needs it.
    if bool(
        middle_uncertain
        | terminal_tie
        | ~torch.isfinite(selected.values[width - 1])
        | ~torch.isfinite(ranked[:num_return]).all()
    ):
        # Mixed repair uses the middle cutoff, so any omitted root is already
        # strictly below the certified middle beam. Only the serial scorer can
        # omit roots based on an early terminal bound.
        if score_mixed is None:
            missing_roots = remaining[
                (~repair_mask) & (root_scores[remaining] >= selected.values[-1])
            ]
            if missing_roots.numel():
                tokens, scores = score(1, roots[missing_roots, None], missing_roots)
                first_tokens[missing_roots] = tokens
                first_scores[missing_roots] = scores
                selected = (root_scores[:, None] + first_scores).flatten().topk(width)
        if not bool(torch.isfinite(selected.values[-1])):
            return None

        # Native flat indices identify a child even when its middle beam
        # position changes. Reuse the early spine and the first terminal patch.
        known = torch.cat((spine_flat, flat[tail]))
        known_tokens = torch.cat((early_tokens, final_tokens[tail]))
        known_scores = torch.cat((early_scores, cached_scores[tail]))
        flat = selected.indices
        parent = flat // candidate_width
        prefixes = torch.stack((roots[parent], first_tokens.flatten()[flat]), dim=1)
        matches = flat[:, None] == known[None, :]
        cached = matches.any(dim=1)
        slots = matches.to(torch.int32).argmax(dim=1)
        final_tokens = known_tokens[slots]
        cached_scores = known_scores[slots].masked_fill(~cached[:, None], -torch.inf)
        bound = (
            (selected.values[:, None] + cached_scores).flatten().topk(width).values[-1]
        )
        tail = indices[(~cached) & (selected.values >= bound)]
        if tail.numel():
            tokens, scores = score(2, prefixes[tail], parent[tail])
            final_tokens[tail] = tokens
            cached_scores[tail] = scores
        if not bool(
            torch.isfinite(
                (selected.values[:, None] + cached_scores)
                .flatten()
                .topk(num_return)
                .values[-1]
            )
        ):
            return None
        select_width = width
    return DualWiSPCandidates(
        parent, selected.values, prefixes, final_tokens, cached_scores, select_width
    )
