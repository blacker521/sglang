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
"""TriSpec-BB: Exact dual-certificate branch-and-bound + zero-training
OnlineBayes witness scouting for wide trie-constrained beam search.

When enabled via ``--enable-beam-trispec`` and a trie-constrained beam request
asks for ``n < beam_width`` sequences (with ``beam_width >= min_beam_width``),
TriSpec replaces full-width ``beam_width`` decode waves with adaptive small
waves (typically 128-256 rows instead of 500-2000) while preserving 100%
mathematical exactness with respect to full width-B trie beam search:

Theorem 1 (Exact Dual-Certificate Pruning):
    Because every full-vocabulary token log-probability satisfies
    ``log p(t | prefix) <= 0``, cumulative log-probabilities are monotonically
    non-increasing along every trie path: ``s0(a) >= s1(a, b) >= s2(a, b, c)``.
    Let ``tau_K`` be the K-th highest exact completed leaf score found so far
    (``K = n``). Once:
      (1) every root ``a`` in the top-B root frontier ``R_B`` with
          ``s0(a) >= tau_K`` has been evaluated at depth 1, and
      (2) every pair ``(a, b)`` in the global top-B pair frontier ``P_B`` with
          ``s1(a, b) >= tau_K`` has been evaluated at depth 2,
    no unevaluated root or pair can produce a leaf with score ``>= tau_K``, so
    the retained top-K leaves are mathematically identical to exact width-B
    beam search.

Zero-training OnlineBayes witness estimation (``OnlineBayesBeamDrafter``) uses
static trie degree/unary priors plus online Empirical Bayes EMA tables updated
lock-free on GPU from verified target outputs to size and prioritize waves with
minimal extra rounds (minimizing both mean latency and P99 tail latency).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from safetensors import safe_open

from sglang.srt.beam_search.beam_group import BeamResult
from sglang.srt.beam_search.joint_select import (
    topk_by_score_and_rank,
    trie_extension_ranks,
)

if TYPE_CHECKING:
    from sglang.srt.beam_search.beam_group import BeamGroup
    from sglang.srt.beam_search.trie_constraint import BeamTrieConstraint

logger = logging.getLogger(__name__)

# Hardware-roofline-aligned wave buckets (matches standard CUDA graph buckets).
_DEFAULT_WAVE_BUCKETS = (64, 128, 256, 384, 512, 768, 1024, 1536, 2048)


@dataclass(frozen=True)
class TriSpecConfig:
    """Resolved TriSpec-BB configuration (opt-in, disabled by default)."""

    enabled: bool = False
    online_bayes: bool = True
    legal_renorm: bool = False
    min_beam_width: int = 256
    initial_width: Optional[int] = None
    d2_chunk_width: Optional[int] = None
    max_wave_width: int = 1024
    # Wave-1 scouting cap keeps initial D1 on the GPU roofline sweet spot while
    # allowing up to max_wave_width in a single exact residual certification wave.
    wave1_scout_cap: int = 512
    # Witness estimation margins (nats) calibrated for minimax P99 / 2-step rate.
    r1_margin_nats: float = 0.35
    d2_margin_nats: float = 0.25
    anchor_frac_d1: float = 0.95
    anchor_frac_d2: float = 0.80

    @classmethod
    def from_runtime_context(cls) -> Optional["TriSpecConfig"]:
        try:
            from sglang.srt.runtime_context import get_spec

            spec = get_spec()
        except Exception:
            return None
        enabled = bool(getattr(spec, "enable_beam_trispec", False))
        legal_renorm = bool(getattr(spec, "beam_trispec_legal_renorm", False))
        if not enabled and not legal_renorm:
            return None
        return cls(
            enabled=enabled,
            online_bayes=bool(getattr(spec, "beam_trispec_online_bayes", True)),
            legal_renorm=legal_renorm,
            min_beam_width=max(2, int(getattr(spec, "beam_trispec_min_beam_width", 256))),
            initial_width=getattr(spec, "beam_trispec_initial_width", None),
            d2_chunk_width=getattr(spec, "beam_trispec_d2_chunk_width", None),
            max_wave_width=max(2, int(getattr(spec, "beam_trispec_max_wave_width", 1024))),
        )


def _snap_wave_width(target: int, cap: int, min_width: int = 2) -> int:
    """Snap a target wave width up to a roofline/CUDA-graph-friendly bucket."""
    if cap <= min_width:
        return max(2, cap)
    target = max(min_width, min(target, cap))
    for bucket in _DEFAULT_WAVE_BUCKETS:
        if bucket >= target:
            return min(bucket, cap)
    return cap


def _sorted_membership(
    query_keys: torch.Tensor, sorted_ref_keys: torch.Tensor
) -> torch.Tensor:
    """Vectorized GPU membership test against a sorted 1-D int64 key tensor."""
    if query_keys.numel() == 0:
        return torch.zeros(0, dtype=torch.bool, device=query_keys.device)
    if sorted_ref_keys.numel() == 0:
        return torch.zeros(query_keys.numel(), dtype=torch.bool, device=query_keys.device)
    pos = torch.searchsorted(sorted_ref_keys, query_keys)
    safe = pos.clamp_max(sorted_ref_keys.numel() - 1)
    return (pos < sorted_ref_keys.numel()) & (sorted_ref_keys[safe] == query_keys)


def _extract_history_c0_scores(
    input_ids: Sequence[int], token_start_d0: int, codebook_size: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract recency-weighted user-history depth-0 SID resonance (~0.03ms)."""
    if not input_ids:
        empty = np.empty(0, dtype=np.int64)
        return empty, np.empty(0, dtype=np.float32)
    ids = np.asarray(input_ids, dtype=np.int64)
    mask = (ids >= token_start_d0) & (ids < token_start_d0 + codebook_size)
    if not mask.any():
        empty = np.empty(0, dtype=np.int64)
        return empty, np.empty(0, dtype=np.float32)
    pos = np.nonzero(mask)[0]
    rel = ids[pos] - token_start_d0
    weights = 0.4 + 0.6 * (pos.astype(np.float32) / float(max(ids.size, 1)))
    uniq, inv = np.unique(rel, return_inverse=True)
    agg = np.zeros(uniq.size, dtype=np.float32)
    np.add.at(agg, inv, weights)
    return uniq, agg


class OnlineBayesBeamDrafter:
    """Zero-training, zero-checkpoint Empirical Bayes witness estimator.

    Combines static trie structural statistics (root/pair branching degree and
    unary-child fraction extracted directly from ``trie_output_head.safetensors``)
    with GPU-resident online Empirical Bayes EMA tables updated lock-free from
    exact target beam outputs.
    """

    def __init__(
        self,
        trie_constraint: BeamTrieConstraint,
        device: torch.device,
        *,
        enable_online_update: bool = True,
        decay: float = 0.996,
        g0_shrink: float = 5.0,
        g2_shrink: float = 3.0,
    ) -> None:
        cfg = trie_constraint.config
        self.codebook_size = int(cfg.codebook_size)
        self.token_start_d0 = int(cfg.token_start_for_depth(0))
        self.device = device
        self.enable_online_update = bool(enable_online_update)
        self.decay = float(decay)
        self.g0_shrink = float(g0_shrink)
        self.g2_shrink = float(g2_shrink)
        self.n_observed: int = 0

        with safe_open(cfg.tensor_path, framework="pt", device="cpu") as data:
            a_keys = data.get_tensor("root_token_ids").numpy().astype(np.int64, copy=False)
            b_keys = data.get_tensor("level1_token_ids").numpy().astype(np.int64, copy=False)
            a_offsets = data.get_tensor("level1_offsets").numpy().astype(np.int64, copy=False)
            c_offsets = data.get_tensor("level2_offsets").numpy().astype(np.int64, copy=False)
            c_values = data.get_tensor("level2_token_ids").numpy().astype(np.int64, copy=False)

        size = self.codebook_size
        d1_deg_per_a = np.diff(a_offsets)
        d2_deg_per_ab = np.diff(c_offsets)
        self.max_d1_fanout = int(d1_deg_per_a.max()) if d1_deg_per_a.size else 1
        self.max_d2_fanout = int(d2_deg_per_ab.max()) if d2_deg_per_ab.size else 1

        # Static per-root priors indexed by depth-0 code in [0, codebook_size).
        root_outdeg = np.ones(size, dtype=np.float32)
        root_outdeg[a_keys] = np.maximum(d1_deg_per_a.astype(np.float32), 1.0)
        root_log_outdeg = np.log(root_outdeg)

        is_unary_ab = (d2_deg_per_ab == 1).astype(np.float32)
        unary_cumsum = np.concatenate(([0.0], np.cumsum(is_unary_ab, dtype=np.float64)))
        unary_counts_a = unary_cumsum[a_offsets[1:]] - unary_cumsum[a_offsets[:-1]]
        root_unary_frac = np.zeros(size, dtype=np.float32)
        root_unary_frac[a_keys] = (
            unary_counts_a / np.maximum(d1_deg_per_a, 1)
        ).astype(np.float32)

        self.root_log_outdeg = torch.from_numpy(root_log_outdeg).to(device)
        self.root_unary_frac = torch.from_numpy(root_unary_frac).to(device)

        # Static per-(c0, c1) pair lookup table for D2 outdeg, unary c2, & online EMA.
        a_for_b = np.repeat(a_keys, d1_deg_per_a)
        ab_keys = a_for_b * size + b_keys
        order = np.argsort(ab_keys)
        ab_keys_sorted = ab_keys[order]
        d2_deg_sorted = np.maximum(d2_deg_per_ab[order].astype(np.float32), 1.0)
        raw_unary_c2 = np.where(
            d2_deg_per_ab == 1,
            c_values[np.minimum(c_offsets[:-1], max(len(c_values) - 1, 0))],
            -1,
        ).astype(np.int64)

        self.pair_keys = torch.from_numpy(ab_keys_sorted).to(device)
        self.pair_outdeg = torch.from_numpy(d2_deg_sorted).to(device)
        self.pair_unary_c2 = torch.from_numpy(raw_unary_c2[order]).to(device)

        # Online Empirical Bayes EMA tables (0 weights, 0 training).
        self.g0_sum = torch.zeros(size, dtype=torch.float32, device=device)
        self.g0_cnt = torch.zeros(size, dtype=torch.float32, device=device)
        self.g2_sum = torch.zeros(ab_keys_sorted.size, dtype=torch.float32, device=device)
        self.g2_cnt = torch.zeros(ab_keys_sorted.size, dtype=torch.float32, device=device)
        self._hc0_buf = torch.zeros(size, dtype=torch.float32, device=device)
        # Online self-calibration of tau_K and intra-step D1 cutoff (0-training EMA).
        self.tau0_bias_ema: float = 0.0
        self.tau0_bias_cnt: int = 0
        self.tau2_bias_ema: float = 0.0
        self.tau2_bias_cnt: int = 0
        self.tau_d1_drop_ema: Dict[int, float] = {}
        self.tau_d1_drop_cnt: Dict[int, int] = {}

    def _lookup_pair_indices(
        self, pair_keys: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        pos = torch.searchsorted(self.pair_keys, pair_keys)
        safe = pos.clamp_max(self.pair_keys.numel() - 1)
        valid = (pos < self.pair_keys.numel()) & (self.pair_keys[safe] == pair_keys)
        return safe, valid

    def lookup_unary_c2(self, pair_keys: torch.Tensor) -> torch.Tensor:
        """Return unique legal depth-2 code (>=0) for unary pairs, else -1."""
        if pair_keys.numel() == 0:
            return torch.empty(0, dtype=torch.int64, device=self.device)
        idx, valid = self._lookup_pair_indices(pair_keys)
        return torch.where(
            valid,
            self.pair_unary_c2[idx],
            torch.full_like(pair_keys, -1),
        )

    def observe_d1_cutoff(self, beam_width: int, s0_max: float, tau_d1: float) -> None:
        """Online zero-training EMA of intra-step D1 cutoff drop (tau_B^(1) - s0[0])."""
        if not self.enable_online_update:
            return
        if not (np.isfinite(s0_max) and np.isfinite(tau_d1)):
            return
        drop = max(-20.0, min(0.0, tau_d1 - s0_max))
        cnt = self.tau_d1_drop_cnt.get(beam_width, 0) + 1
        self.tau_d1_drop_cnt[beam_width] = cnt
        prev = self.tau_d1_drop_ema.get(beam_width, drop)
        alpha = max(0.12, 1.0 / cnt)
        self.tau_d1_drop_ema[beam_width] = (1.0 - alpha) * prev + alpha * drop

    def score_d0_witness(
        self,
        c0_codes: torch.Tensor,
        s0: torch.Tensor,
        origin_input_ids: Sequence[int],
    ) -> torch.Tensor:
        """Predict best achievable 3-token leaf score ``v0 = s0 + g0_hat``."""
        if c0_codes.numel() == 0:
            return torch.empty(0, dtype=torch.float32, device=s0.device)

        # Vectorized user-history c0 resonance.
        uniq_np, agg_np = _extract_history_c0_scores(
            origin_input_ids, self.token_start_d0, self.codebook_size
        )
        if uniq_np.size > 0:
            u_idx = torch.from_numpy(uniq_np).to(device=self.device, dtype=torch.long)
            u_val = torch.from_numpy(agg_np).to(device=self.device, dtype=torch.float32)
            self._hc0_buf[u_idx] = u_val
            hc0 = self._hc0_buf[c0_codes].clone()
            self._hc0_buf[u_idx] = 0.0
        else:
            hc0 = torch.zeros(c0_codes.numel(), dtype=torch.float32, device=self.device)

        if self.codebook_size <= 1024:
            prior = (
                -0.95
                - 0.14 * self.root_log_outdeg[c0_codes]
                + 0.45 * self.root_unary_frac[c0_codes]
            ).clamp(max=-0.05)
            h_boost = 0.45 * torch.log1p(hc0)
        else:
            prior = (
                -2.10
                - 0.22 * self.root_log_outdeg[c0_codes]
                + 0.75 * self.root_unary_frac[c0_codes]
            ).clamp(max=-0.05)
            h_boost = 0.75 * torch.log1p(hc0)

        if self.enable_online_update:
            cnt = self.g0_cnt[c0_codes]
            s_val = self.g0_sum[c0_codes]
            g0_eb = (s_val + self.g0_shrink * prior) / (cnt + self.g0_shrink)
        else:
            g0_eb = prior
        g0_hat = (g0_eb + h_boost).clamp(min=-12.0, max=-0.02)
        return s0 + g0_hat

    def score_d2_witness(
        self, pair_keys: torch.Tensor, s1: torch.Tensor
    ) -> torch.Tensor:
        """Predict best achievable leaf score ``v2 = s1 + g2_hat`` for D2 pairs."""
        if pair_keys.numel() == 0:
            return torch.empty(0, dtype=torch.float32, device=s1.device)
        idx, valid = self._lookup_pair_indices(pair_keys)
        deg2 = torch.where(
            valid,
            self.pair_outdeg[idx],
            torch.ones(pair_keys.numel(), dtype=torch.float32, device=self.device),
        )
        is_unary = deg2 == 1.0
        # Full-vocabulary log-softmax D2 prior (Mode A: even unary children have
        # non-zero probability mass outside the single legal leaf).
        prior = torch.where(
            is_unary,
            torch.full_like(deg2, -0.85),
            -1.05 - 0.25 * torch.log(deg2),
        )
        if self.enable_online_update:
            cnt = torch.where(valid, self.g2_cnt[idx], torch.zeros_like(deg2))
            s_val = torch.where(valid, self.g2_sum[idx], torch.zeros_like(deg2))
            g2_eb = (s_val + self.g2_shrink * prior) / (cnt + self.g2_shrink)
        else:
            g2_eb = prior
        g2_hat = g2_eb.clamp(min=-10.0, max=-0.05)
        return s1 + g2_hat

    def observe_tau_calibration(
        self,
        tau_true: float,
        tau0_pred: Optional[float],
        tau2_pred: Optional[float],
    ) -> None:
        """Online zero-sync scalar EMA calibrating tau_K witness bias."""
        if not self.enable_online_update or not np.isfinite(tau_true):
            return
        if tau0_pred is not None and np.isfinite(tau0_pred):
            err0 = max(-4.0, min(4.0, tau_true - tau0_pred))
            self.tau0_bias_cnt += 1
            alpha0 = max(0.08, 1.0 / self.tau0_bias_cnt)
            self.tau0_bias_ema = (1.0 - alpha0) * self.tau0_bias_ema + alpha0 * err0
        if tau2_pred is not None and np.isfinite(tau2_pred):
            err2 = max(-3.0, min(3.0, tau_true - tau2_pred))
            self.tau2_bias_cnt += 1
            alpha2 = max(0.08, 1.0 / self.tau2_bias_cnt)
            self.tau2_bias_ema = (1.0 - alpha2) * self.tau2_bias_ema + alpha2 * err2

    @torch.inference_mode()
    def observe_verified(
        self,
        root_c0: torch.Tensor,
        root_s0: torch.Tensor,
        pair_c0: torch.Tensor,
        pair_keys: torch.Tensor,
        pair_s1: torch.Tensor,
        leaf_c0: torch.Tensor,
        leaf_pair_keys: torch.Tensor,
        leaf_s2: torch.Tensor,
    ) -> None:
        """Lock-free GPU online Empirical Bayes EMA update (<0.05ms)."""
        if not self.enable_online_update:
            return
        self.n_observed += 1
        if self.n_observed % 64 == 0:
            self.g0_sum.mul_(self.decay)
            self.g0_cnt.mul_(self.decay)
            self.g2_sum.mul_(self.decay)
            self.g2_cnt.mul_(self.decay)

        if root_c0.numel() == 0 or pair_c0.numel() == 0:
            return

        lut_s0 = torch.full(
            (self.codebook_size,),
            float("-inf"),
            dtype=torch.float32,
            device=self.device,
        )
        lut_s0[root_c0] = root_s0

        # Update per-root g0 EMA from verified leaves (or D1 fallback).
        d1_cond = (pair_s1 - lut_s0[pair_c0]).clamp(min=-12.0, max=0.0)
        best_d1 = torch.full(
            (self.codebook_size,),
            float("-inf"),
            dtype=torch.float32,
            device=self.device,
        )
        best_d1.scatter_reduce_(0, pair_c0, d1_cond, reduce="amax", include_self=True)

        if leaf_c0.numel() > 0:
            l_gain = (leaf_s2 - lut_s0[leaf_c0]).clamp(min=-12.0, max=0.0)
            best_lf = torch.full(
                (self.codebook_size,),
                float("-inf"),
                dtype=torch.float32,
                device=self.device,
            )
            best_lf.scatter_reduce_(0, leaf_c0, l_gain, reduce="amax", include_self=True)
            has_lf = torch.isfinite(best_lf)
            upd_mask = has_lf | torch.isfinite(best_d1)
            g0_obs = torch.where(has_lf, best_lf, best_d1 - 0.55)
        else:
            upd_mask = torch.isfinite(best_d1)
            g0_obs = best_d1 - 0.55

        # Zero-sync masked GPU scatter-add for per-root g0 EMA.
        upd_f = upd_mask.to(torch.float32)
        g0_safe = torch.where(upd_mask, g0_obs.clamp(min=-12.0, max=0.0), torch.zeros_like(g0_obs))
        self.g0_sum.add_(g0_safe)
        self.g0_cnt.add_(upd_f)

        # Zero-sync masked GPU scatter-add for per-pair g2 EMA.
        if leaf_pair_keys.numel() > 0 and pair_keys.numel() > 0:
            p_sorted, p_ord = pair_keys.sort()
            p_pos = torch.searchsorted(p_sorted, leaf_pair_keys).clamp_max(
                p_sorted.numel() - 1
            )
            matched = p_sorted[p_pos] == leaf_pair_keys
            m_s1 = pair_s1[p_ord[p_pos]]
            g2_gain = (leaf_s2 - m_s1).clamp(min=-10.0, max=0.0)
            idx, valid = self._lookup_pair_indices(leaf_pair_keys)
            use = matched & valid
            use_f = use.to(torch.float32)
            self.g2_sum.index_add_(0, idx, torch.where(use, g2_gain, torch.zeros_like(g2_gain)))
            self.g2_cnt.index_add_(0, idx, use_f)


def _topk_by_sid(scores: torch.Tensor, sid_keys: torch.Tensor, k: int) -> torch.Tensor:
    by_sid = sid_keys.argsort()
    return by_sid[scores[by_sid].argsort(descending=True, stable=True)[:k]]


@dataclass
class _StagedWaveLogits:
    """Pure GPU outputs staged during select_* and consumed in commit_*."""

    tick: int
    depth: int
    top_logprobs: torch.Tensor
    top_tokens: torch.Tensor
    # Snapshot of newly allocated KV slots for this wave (set on decode waves).
    wave_kv_slots: Optional[torch.Tensor] = None


@dataclass
class TriSpecGroupState:
    """Per-request TriSpec-BB search state attached to a BeamGroup."""

    beam_width: int
    top_k: int
    max_wave_width: int
    prompt_len: int
    device: torch.device

    # Active wave descriptors consumed by prepare_for_decode & build_trie_row_levels.
    active_depth: int = 0
    target_pre_decode_seq_len: int = 0
    wave_width: int = 0
    wave_real_count: int = 0
    wave_prefix_codes: Optional[torch.Tensor] = None  # [wave_width, depth] int64
    wave_c0_codes: Optional[torch.Tensor] = None  # [wave_real_count] int64 (D1 wave)
    wave_s0_scores: Optional[torch.Tensor] = None  # [wave_real_count] float32 (D1 wave)
    wave_pair_c0: Optional[torch.Tensor] = None  # [wave_real_count] int64 (D2 wave)
    wave_pair_c1: Optional[torch.Tensor] = None  # [wave_real_count] int64 (D2 wave)
    wave_pair_keys: Optional[torch.Tensor] = None  # [wave_real_count] int64 (D2 wave)
    wave_pair_s1: Optional[torch.Tensor] = None  # [wave_real_count] float32 (D2 wave)

    # Global exact frontier state.
    all_root_c0: Optional[torch.Tensor] = None  # [N0] int64
    all_root_s0: Optional[torch.Tensor] = None  # [N0] float32
    pending_d1_c0: Optional[torch.Tensor] = None  # [U1] int64 (sorted desc by s0)
    pending_d1_s0: Optional[torch.Tensor] = None  # [U1] float32

    # Global top-B evaluated D1 pairs (sorted descending by s1).
    pair_c0: Optional[torch.Tensor] = None  # [P] int64
    pair_c1: Optional[torch.Tensor] = None  # [P] int64
    pair_keys: Optional[torch.Tensor] = None  # [P] int64 (c0 * V + c1)
    pair_s1: Optional[torch.Tensor] = None  # [P] float32
    pair_d1_slot: Optional[torch.Tensor] = None  # [P] int32

    # Sorted set of pair_keys already evaluated at D2.
    eval_d2_keys: Optional[torch.Tensor] = None  # [E2] int64 sorted

    # Best completed leaves (deduped, filtered to current top-B pairs, sorted desc by s2).
    leaf_c0: Optional[torch.Tensor] = None  # [L] int64
    leaf_c1: Optional[torch.Tensor] = None  # [L] int64
    leaf_c2: Optional[torch.Tensor] = None  # [L] int64
    leaf_pair_keys: Optional[torch.Tensor] = None  # [L] int64
    leaf_s2: Optional[torch.Tensor] = None  # [L] float32

    # KV lifecycle tracking (100% exact slot accounting for invariant_checker).
    all_d1_kv_slots: List[torch.Tensor] = field(default_factory=list)
    inflight_d2_kv_slots: Optional[torch.Tensor] = None
    owned_decode_kv_count: int = 0

    # Staged GPU wave output awaiting commit_*.
    staged: Optional[_StagedWaveLogits] = None

    # Witness prediction snapshots for online scalar tau bias calibration.
    tau0_pred_raw: Optional[float] = None
    tau2_pred_raw: Optional[float] = None

    # Telemetry & completion flags.
    d1_evaluated_count: int = 0
    d2_evaluated_count: int = 0
    d2_unary_collapsed: int = 0
    decode_waves: int = 0
    # Fast-path flags for overlapped two-wave legal-set decoding with n == B.
    wide_static_wave1: bool = False
    is_final_wave: bool = False
    launch_done: bool = False
    finished: bool = False

    def remaining_decode_slot_budget(self) -> int:
        rem_d1 = max(self.beam_width - self.d1_evaluated_count, 0)
        return rem_d1 + self.max_wave_width

    def has_leaves(self) -> bool:
        return self.leaf_s2 is not None and self.leaf_s2.numel() > 0


class TriSpecEngine:
    """Collaborator owned by BeamCoordinator driving TriSpec-BB waves."""

    def __init__(
        self,
        trie_constraint: BeamTrieConstraint,
        config: TriSpecConfig,
        device: torch.device,
    ) -> None:
        self.trie_constraint = trie_constraint
        self.config = config
        self.device = device
        self.codebook_size = int(trie_constraint.config.codebook_size)
        self.token_start_d0 = int(trie_constraint.config.token_start_for_depth(0))
        self.token_start_d1 = int(trie_constraint.config.token_start_for_depth(1))
        self.token_start_d2 = int(trie_constraint.config.token_start_for_depth(2))
        self.drafter = OnlineBayesBeamDrafter(
            trie_constraint,
            device,
            enable_online_update=config.online_bayes,
        )
        # Lightweight aggregate telemetry (optionally logged via env var).
        self.total_requests: int = 0
        self.two_wave_requests: int = 0
        self.total_decode_waves: int = 0
        self.total_d1_rows: int = 0
        self.total_d2_rows: int = 0
        self.total_stock_equiv_rows: int = 0
        self._log_stats = os.environ.get("SGLANG_BEAM_TRISPEC_LOG_STATS", "0") == "1"
        logger.info(
            "Beam TriSpec-BB enabled (legal_renorm=%s, online_bayes=%s, "
            "min_beam_width=%d, max_wave_width=%d, max_fanout=(%d, %d))",
            config.legal_renorm,
            config.online_bayes,
            config.min_beam_width,
            config.max_wave_width,
            self.drafter.max_d1_fanout,
            self.drafter.max_d2_fanout,
        )

    def should_enable_for_request(self, beam_width: int, num_return: int) -> bool:
        if not self.config.enabled:
            return False
        if self.config.legal_renorm:
            # Legal-set TriSpec-BB accelerates both n == B (via unary zero-step collapse,
            # intra-step D1 B&B, and skipping full-vocab normalizer) and n < B.
            # Below min_beam_width (default 256), standalone legal-set normalization (skipping
            # full-vocab normalizer without dynamic wave early-sync) is faster.
            return beam_width >= self.config.min_beam_width and num_return <= beam_width
        return beam_width >= self.config.min_beam_width and num_return < beam_width

    def create_group_state(
        self,
        *,
        beam_width: int,
        num_return: int,
        prompt_len: int,
        max_pool_rows: int,
    ) -> TriSpecGroupState:
        wide_return = self.config.legal_renorm and (num_return * 2 >= beam_width)
        effective_max_wave = (
            max(self.config.max_wave_width, beam_width)
            if wide_return
            else self.config.max_wave_width
        )
        cap = min(beam_width, effective_max_wave, max(2, max_pool_rows))
        root_cap = int(self.trie_constraint.level_cardinalities[0])
        wide_static_wave1 = (
            wide_return
            and self.config.initial_width is None
            and beam_width <= cap
            and beam_width <= root_cap
        )
        return TriSpecGroupState(
            beam_width=beam_width,
            top_k=num_return,
            max_wave_width=cap,
            prompt_len=prompt_len,
            device=self.device,
            target_pre_decode_seq_len=prompt_len,
            wide_static_wave1=wide_static_wave1,
        )

    # ------------------------------------------------------------------
    # Launch half (pure GPU, zero D2H sync)
    # ------------------------------------------------------------------

    def stage_prefill(
        self,
        group: BeamGroup,
        leader_logits_row: torch.Tensor,
        leader_normalizer_row: Optional[Sequence[torch.Tensor]],
        tick: int,
        *,
        resize_rows_fn=None,
        stash_tokens_fn=None,
    ) -> None:
        """Compute exact depth-0 top-B roots on GPU and stage for commit_prefill.

        When ``wide_static_wave1`` is active (legal-set normalization with ``n == B`` fitting in one
        wave), Wave 1 width is statically ``B`` so member rows and relayed tokens
        are spawned immediately on the launch path for full CPU/GPU overlap.
        """
        state = group.trispec
        assert state is not None
        prefix_codes = torch.empty((1, 0), dtype=torch.int64, device=self.device)
        top_logprobs, top_tokens = self.trie_constraint.topk_logprobs(
            [leader_logits_row],
            prefix_codes,
            0,
            state.beam_width,
            leader_normalizer_row,
            legal_renorm=self.config.legal_renorm,
        )
        if state.wide_static_wave1 and resize_rows_fn is not None and stash_tokens_fn is not None:
            s0 = top_logprobs[0]
            t0 = top_tokens[0]
            c0 = t0 - self.token_start_d0
            state.all_root_c0 = c0
            state.all_root_s0 = s0
            state.pending_d1_c0 = torch.empty(0, dtype=torch.int64, device=self.device)
            state.pending_d1_s0 = torch.empty(0, dtype=torch.float32, device=self.device)
            if group.leader is not None:
                group.leader.output_ids.append(0)
            self._schedule_d1_wave(
                group,
                c0,
                s0,
                resize_rows_fn=resize_rows_fn,
                stash_tokens_fn=stash_tokens_fn,
            )
            state.staged = None
            return
        state.staged = _StagedWaveLogits(
            tick=tick,
            depth=0,
            top_logprobs=top_logprobs,
            top_tokens=top_tokens,
        )

    def stage_decode_wave(
        self,
        group: BeamGroup,
        pieces: Sequence[torch.Tensor],
        normalizers: Optional[Sequence[torch.Tensor]],
        req_to_token: torch.Tensor,
        tick: int,
    ) -> None:
        """Compute exact depth-1 or depth-2 top-k logprobs on GPU and stage."""
        state = group.trispec
        assert state is not None
        depth = state.active_depth
        assert depth in (1, 2)
        real_n = state.wave_real_count
        wave_w = state.wave_width

        # Account for the wave_w KV slots just allocated by alloc_for_decode
        # so invariant_checker sees exact KV ownership before commit_decode.
        state.owned_decode_kv_count += wave_w
        slot_pos = state.prompt_len if depth == 1 else state.prompt_len + 1
        wave_kv_slots = req_to_token[group.all_rows, slot_pos].clone()
        if depth == 2:
            state.inflight_d2_kv_slots = wave_kv_slots

        # Slice away any 1-row padding (used when real_n == 1 -> wave_w == 2).
        if real_n < wave_w:
            if real_n == 1:
                eval_pieces = [pieces[0]]
                eval_norms = [normalizers[0]] if normalizers is not None else None
            else:
                eval_pieces = [pieces[0], pieces[1][: real_n - 1]]
                eval_norms = (
                    [normalizers[0], normalizers[1][: real_n - 1]]
                    if normalizers is not None
                    else None
                )
            prefix_codes = state.wave_prefix_codes[:real_n]
        else:
            eval_pieces = pieces
            eval_norms = normalizers
            prefix_codes = state.wave_prefix_codes

        if depth == 1:
            num_cand = min(state.beam_width, self.drafter.max_d1_fanout)
            cumulative_logprobs = state.wave_s0_scores
        else:
            num_cand = min(state.top_k, self.drafter.max_d2_fanout)
            cumulative_logprobs = state.wave_pair_s1

        top_logprobs, top_tokens = self.trie_constraint.topk_logprobs(
            eval_pieces,
            prefix_codes,
            depth,
            num_cand,
            eval_norms,
            legal_renorm=self.config.legal_renorm,
            cumulative_logprobs=cumulative_logprobs,
        )
        state.staged = _StagedWaveLogits(
            tick=tick,
            depth=depth,
            top_logprobs=top_logprobs,
            top_tokens=top_tokens,
            wave_kv_slots=wave_kv_slots,
        )
        if state.is_final_wave and depth == 2:
            state.launch_done = True

    # ------------------------------------------------------------------
    # Commit half (runs when forward_stream is synchronized and idle)
    # ------------------------------------------------------------------

    def commit_prefill(
        self,
        group: BeamGroup,
        *,
        resize_rows_fn,
        stash_tokens_fn,
    ) -> bool:
        """Select Wave 1 roots via OnlineBayes witness scouting and prepare Wave 1."""
        state = group.trispec
        assert state is not None
        staged = state.staged
        if staged is None or staged.depth != 0:
            return False
        state.staged = None

        s0 = staged.top_logprobs[0]
        t0 = staged.top_tokens[0]
        finite = torch.isfinite(s0)
        s0 = s0[finite]
        c0 = t0[finite] - self.token_start_d0

        state.all_root_c0 = c0
        state.all_root_s0 = s0
        nb0 = int(s0.numel())
        if nb0 == 0:
            group.final_results = []
            state.finished = True
            return True

        leader = group.leader
        cap = min(state.max_wave_width, nb0)
        wide_return = self.config.legal_renorm and (state.top_k * 2 >= state.beam_width)
        wave1_cap = cap if wide_return else min(self.config.wave1_scout_cap, cap)
        if self.config.initial_width is not None:
            m1 = max(2, min(int(self.config.initial_width), cap))
            v0 = None
        elif wide_return:
            # Legal-set decoding with n == B (or large n): certify D1 using intra-step
            # tau_B^(1) bound. For B <= 512, run all B roots in one wave (0 D1
            # residuals); for wider B, use online calibrated tau_B^(1) drop EMA.
            v0 = None
            if nb0 <= min(512, cap):
                m1 = nb0
            elif state.beam_width in self.drafter.tau_d1_drop_ema:
                drop_est = self.drafter.tau_d1_drop_ema[state.beam_width]
                thresh = s0[0] + drop_est - self.config.r1_margin_nats
                n1_est = int((s0 >= thresh).sum().item())
                m1 = _snap_wave_width(max(n1_est, 256), cap, min_width=2)
            else:
                m1 = _snap_wave_width(min(512, cap), cap, min_width=2)
        elif nb0 <= wave1_cap:
            # Beam fits inside a single roofline-optimal Wave-1 forward: evaluate
            # all roots contiguously so D1 certification requires 0 extra waves.
            m1 = nb0
            v0 = None
        else:
            origin_ids = leader.origin_input_ids if leader is not None else ()
            v0 = self.drafter.score_d0_witness(c0, s0, origin_ids)
            k_est = min(
                max(
                    state.top_k // 3
                    if self.codebook_size <= 1024
                    else int(state.top_k * 0.75),
                    1,
                ),
                nb0,
            )
            tau0_raw_t = v0.topk(k_est).values[-1]
            tau0_cal_t = tau0_raw_t + self.drafter.tau0_bias_ema
            n1_est_t = (s0 >= (tau0_cal_t - self.config.r1_margin_nats)).sum()
            # Single fused 2-scalar GPU->CPU sync.
            tau0_raw_val, n1_est_f = torch.stack(
                (tau0_raw_t, n1_est_t.to(torch.float32))
            ).tolist()
            state.tau0_pred_raw = float(tau0_raw_val)
            n1_est = int(n1_est_f)
            floor_m1 = min(max(128, 2 * state.top_k), wave1_cap)
            m1 = _snap_wave_width(max(n1_est, floor_m1), wave1_cap, min_width=2)

        if m1 >= nb0:
            sel_idx = torch.arange(nb0, dtype=torch.int64, device=self.device)
            rem_idx = torch.empty(0, dtype=torch.int64, device=self.device)
        elif wide_return:
            # Contiguous top-s0 prefix directly certifies intra-step s0 >= tau_B^(1).
            sel_idx = torch.arange(m1, dtype=torch.int64, device=self.device)
            rem_idx = torch.arange(m1, nb0, dtype=torch.int64, device=self.device)
        else:
            if v0 is None:
                leader = group.leader
                origin_ids = leader.origin_input_ids if leader is not None else ()
                v0 = self.drafter.score_d0_witness(c0, s0, origin_ids)
            n_anc = max(1, int(round(m1 * self.config.anchor_frac_d1)))
            n_wit = m1 - n_anc
            anc_idx = torch.arange(n_anc, dtype=torch.int64, device=self.device)
            if n_wit > 0:
                v_rem = v0.clone()
                v_rem[:n_anc] = float("-inf")
                wit_idx = v_rem.topk(n_wit).indices
                sel_idx = torch.cat((anc_idx, wit_idx), dim=0)
            else:
                sel_idx = anc_idx
            chosen = torch.zeros(nb0, dtype=torch.bool, device=self.device)
            chosen[sel_idx] = True
            rem_idx = torch.where(~chosen)[0]

        wave_c0 = c0[sel_idx]
        wave_s0 = s0[sel_idx]
        state.pending_d1_c0 = c0[rem_idx]
        state.pending_d1_s0 = s0[rem_idx]

        # Leader length placeholder (matches Stock SGLang beam prefill contract).
        if leader is not None:
            leader.output_ids.append(0)

        self._schedule_d1_wave(
            group,
            wave_c0,
            wave_s0,
            resize_rows_fn=resize_rows_fn,
            stash_tokens_fn=stash_tokens_fn,
        )
        return False

    def commit_decode(
        self,
        group: BeamGroup,
        *,
        req_to_token: torch.Tensor,
        storage,
        resize_rows_fn,
        stash_tokens_fn,
    ) -> bool:
        """Process completed D1/D2 wave, check Theorem 1 certificate, plan next wave."""
        state = group.trispec
        assert state is not None
        staged = state.staged
        if staged is None:
            return False
        state.staged = None
        state.decode_waves += 1

        if staged.depth == 1:
            return self._commit_d1_wave(
                group,
                staged,
                req_to_token=req_to_token,
                resize_rows_fn=resize_rows_fn,
                stash_tokens_fn=stash_tokens_fn,
            )
        return self._commit_d2_wave(
            group,
            staged,
            req_to_token=req_to_token,
            storage=storage,
            resize_rows_fn=resize_rows_fn,
            stash_tokens_fn=stash_tokens_fn,
        )

    def _commit_d1_wave(
        self,
        group: BeamGroup,
        staged: _StagedWaveLogits,
        *,
        req_to_token: torch.Tensor,
        resize_rows_fn,
        stash_tokens_fn,
    ) -> bool:
        state = group.trispec
        assert state is not None
        assert staged.wave_kv_slots is not None
        # Retain all allocated D1 KV slots until group finish so any future D2
        # wave can alias its parent's c0 KV slot with zero recomputation.
        state.all_d1_kv_slots.append(staged.wave_kv_slots)

        real_n = state.wave_real_count
        state.d1_evaluated_count += real_n
        c0_wave = state.wave_c0_codes
        s0_wave = state.wave_s0_scores
        slots_wave = staged.wave_kv_slots[:real_n]

        top_lp = staged.top_logprobs  # [real_n, num_cand]
        top_tok = staged.top_tokens  # [real_n, num_cand]
        num_cand = top_lp.shape[1]

        scores = (s0_wave[:, None] + top_lp).reshape(-1)
        lim = min(state.beam_width, int(scores.numel()))
        if lim > 0:
            tie_ranks = trie_extension_ranks(c0_wave[:, None], top_tok, self.codebook_size)
            vals, flat_idx = topk_by_score_and_rank(scores, lim, tie_ranks.reshape(-1))
            fin = torch.isfinite(vals)
            vals = vals[fin]
            flat_idx = flat_idx[fin]
            parent_row = flat_idx // num_cand
            new_c0 = c0_wave[parent_row]
            new_c1 = top_tok.reshape(-1)[flat_idx] - self.token_start_d1
            new_keys = new_c0 * self.codebook_size + new_c1
            new_slots = slots_wave[parent_row]
            self._merge_d1_pairs(state, new_c0, new_c1, new_keys, vals, new_slots)

        return self._plan_next_wave_or_finish(
            group,
            req_to_token=req_to_token,
            resize_rows_fn=resize_rows_fn,
            stash_tokens_fn=stash_tokens_fn,
        )

    def _commit_d2_wave(
        self,
        group: BeamGroup,
        staged: _StagedWaveLogits,
        *,
        req_to_token: torch.Tensor,
        storage,
        resize_rows_fn,
        stash_tokens_fn,
    ) -> bool:
        state = group.trispec
        assert state is not None

        # Free temporary D2 KV slots immediately (D2 leaf KV is never read again).
        if state.inflight_d2_kv_slots is not None:
            d2_slots = state.inflight_d2_kv_slots
            state.inflight_d2_kv_slots = None
            storage.free_tokens(d2_slots)
            state.owned_decode_kv_count -= int(d2_slots.numel())

        real_n = state.wave_real_count
        state.d2_evaluated_count += real_n
        p_c0 = state.wave_pair_c0
        p_c1 = state.wave_pair_c1
        p_keys = state.wave_pair_keys
        p_s1 = state.wave_pair_s1

        # Record these pair keys in sorted eval_d2_keys.
        if state.eval_d2_keys is None or state.eval_d2_keys.numel() == 0:
            state.eval_d2_keys = p_keys.sort().values
        else:
            state.eval_d2_keys = torch.cat((state.eval_d2_keys, p_keys), dim=0).sort().values

        top_lp = staged.top_logprobs  # [real_n, num_cand]
        top_tok = staged.top_tokens  # [real_n, num_cand]
        num_cand = top_lp.shape[1]

        scores = (p_s1[:, None] + top_lp).reshape(-1)
        lim = min(state.top_k, int(scores.numel()))
        if lim > 0:
            tie_ranks = trie_extension_ranks(torch.stack((p_c0, p_c1), dim=1), top_tok, self.codebook_size)
            vals, flat_idx = topk_by_score_and_rank(scores, lim, tie_ranks.reshape(-1))
            fin = torch.isfinite(vals)
            vals = vals[fin]
            flat_idx = flat_idx[fin]
            parent_row = flat_idx // num_cand
            new_c0 = p_c0[parent_row]
            new_c1 = p_c1[parent_row]
            new_c2 = top_tok.reshape(-1)[flat_idx] - self.token_start_d2
            new_pk = p_keys[parent_row]
            self._merge_leaves(state, new_c0, new_c1, new_c2, new_pk, vals)

        return self._plan_next_wave_or_finish(
            group,
            req_to_token=req_to_token,
            resize_rows_fn=resize_rows_fn,
            stash_tokens_fn=stash_tokens_fn,
        )

    def _merge_d1_pairs(
        self,
        state: TriSpecGroupState,
        new_c0: torch.Tensor,
        new_c1: torch.Tensor,
        new_keys: torch.Tensor,
        new_s1: torch.Tensor,
        new_slots: torch.Tensor,
    ) -> None:
        if state.pair_s1 is None or state.pair_s1.numel() == 0:
            state.pair_c0 = new_c0
            state.pair_c1 = new_c1
            state.pair_keys = new_keys
            state.pair_s1 = new_s1
            state.pair_d1_slot = new_slots
            return
        all_c0 = torch.cat((state.pair_c0, new_c0), dim=0)
        all_c1 = torch.cat((state.pair_c1, new_c1), dim=0)
        all_keys = torch.cat((state.pair_keys, new_keys), dim=0)
        all_s1 = torch.cat((state.pair_s1, new_s1), dim=0)
        all_slots = torch.cat((state.pair_d1_slot, new_slots), dim=0)
        keep = min(state.beam_width, int(all_s1.numel()))
        idx = _topk_by_sid(all_s1, all_keys, keep)
        top_s1 = all_s1[idx]
        state.pair_c0 = all_c0[idx]
        state.pair_c1 = all_c1[idx]
        state.pair_keys = all_keys[idx]
        state.pair_s1 = top_s1
        state.pair_d1_slot = all_slots[idx]

        # Boundary exactness guard: ensure retained leaves belong to current top-B pairs.
        if state.leaf_pair_keys is not None and state.leaf_pair_keys.numel() > 0:
            topb_sorted = state.pair_keys.sort().values
            in_topb = _sorted_membership(state.leaf_pair_keys, topb_sorted)
            if not bool(in_topb.all().item()):
                # A truncated leaf may now be needed even if its prefix was
                # already evaluated. Replay D2 over the new frontier with the
                # retained D1 KV instead of certifying from an incomplete pool.
                state.eval_d2_keys = None
                state.leaf_c0 = None
                state.leaf_c1 = None
                state.leaf_c2 = None
                state.leaf_pair_keys = None
                state.leaf_s2 = None

    def _merge_leaves(
        self,
        state: TriSpecGroupState,
        new_c0: torch.Tensor,
        new_c1: torch.Tensor,
        new_c2: torch.Tensor,
        new_pk: torch.Tensor,
        new_s2: torch.Tensor,
    ) -> None:
        if state.leaf_s2 is None or state.leaf_s2.numel() == 0:
            all_c0, all_c1, all_c2 = new_c0, new_c1, new_c2
            all_pk, all_s2 = new_pk, new_s2
        else:
            all_c0 = torch.cat((state.leaf_c0, new_c0), dim=0)
            all_c1 = torch.cat((state.leaf_c1, new_c1), dim=0)
            all_c2 = torch.cat((state.leaf_c2, new_c2), dim=0)
            all_pk = torch.cat((state.leaf_pair_keys, new_pk), dim=0)
            all_s2 = torch.cat((state.leaf_s2, new_s2), dim=0)
        keep = min(state.top_k, int(all_s2.numel()))
        idx = _topk_by_sid(all_s2, all_pk * self.codebook_size + all_c2, keep)
        top_s2 = all_s2[idx]
        state.leaf_c0 = all_c0[idx]
        state.leaf_c1 = all_c1[idx]
        state.leaf_c2 = all_c2[idx]
        state.leaf_pair_keys = all_pk[idx]
        state.leaf_s2 = top_s2

    def _current_tau_k(self, state: TriSpecGroupState) -> float:
        if state.leaf_s2 is None or state.leaf_s2.numel() < state.top_k:
            return float("-inf")
        return float(state.leaf_s2[state.top_k - 1].item())

    def _current_tau_d1(self, state: TriSpecGroupState) -> float:
        """Exact intra-step Depth-1 B-th pair threshold tau_B^(1)."""
        if state.pair_s1 is None or state.pair_s1.numel() < state.beam_width:
            return float("-inf")
        return float(state.pair_s1[state.beam_width - 1].item())

    def _collapse_unary_d2_pairs(self, state: TriSpecGroupState) -> int:
        """Legal-set normalization makes unary collapse exact: outdeg(c0, c1) == 1 -> delta == 0.0."""
        if not self.config.legal_renorm or state.pair_keys is None or state.pair_keys.numel() == 0:
            return 0
        already = (
            _sorted_membership(state.pair_keys, state.eval_d2_keys)
            if state.eval_d2_keys is not None and state.eval_d2_keys.numel() > 0
            else torch.zeros(state.pair_keys.numel(), dtype=torch.bool, device=self.device)
        )
        unsc_idx = torch.where(~already)[0]
        if unsc_idx.numel() == 0:
            return 0
        unsc_keys = state.pair_keys[unsc_idx]
        u_c2 = self.drafter.lookup_unary_c2(unsc_keys)
        is_unary = u_c2 >= 0
        u_local = torch.where(is_unary)[0]
        if u_local.numel() == 0:
            return 0
        u_idx = unsc_idx[u_local]
        u_keys = state.pair_keys[u_idx]
        if state.eval_d2_keys is None or state.eval_d2_keys.numel() == 0:
            state.eval_d2_keys = u_keys.sort().values
        else:
            state.eval_d2_keys = torch.cat((state.eval_d2_keys, u_keys), dim=0).sort().values
        self._merge_leaves(
            state,
            state.pair_c0[u_idx],
            state.pair_c1[u_idx],
            u_c2[u_local],
            u_keys,
            state.pair_s1[u_idx],
        )
        cnt = int(u_local.numel())
        state.d2_unary_collapsed += cnt
        return cnt

    def _plan_next_wave_or_finish(
        self,
        group: BeamGroup,
        *,
        req_to_token: torch.Tensor,
        resize_rows_fn,
        stash_tokens_fn,
    ) -> bool:
        """Apply exact Theorem 1 dual certificate (and exact unary collapse) to finish or schedule."""
        state = group.trispec
        assert state is not None

        wide_return = self.config.legal_renorm and (state.top_k * 2 >= state.beam_width)

        if wide_return:
            # Legal-set decoding with n == B (or large n):
            # 1) Certify exact Depth-1 top-B frontier P_B first via intra-step tau_B^(1).
            tau_d1_eff = max(self._current_tau_d1(state), self._current_tau_k(state))
            rem_d1_count = 0
            if state.pending_d1_s0 is not None and state.pending_d1_s0.numel() > 0:
                rem_d1_count = int((state.pending_d1_s0 >= tau_d1_eff).sum().item())
            if rem_d1_count > 0:
                return self._schedule_residual_d1_chunk(
                    group,
                    tau_k=tau_d1_eff,
                    resize_rows_fn=resize_rows_fn,
                    stash_tokens_fn=stash_tokens_fn,
                )

            # 2) Depth-1 P_B is 100% certified! Instantly collapse all unary D2 pairs (0 GPU rows).
            self._collapse_unary_d2_pairs(state)
            tau_k = self._current_tau_k(state)

            # 3) Run ONLY remaining non-unary D2 pairs with s1 >= tau_K.
            if state.pair_s1 is not None and state.pair_s1.numel() > 0:
                already = (
                    _sorted_membership(state.pair_keys, state.eval_d2_keys)
                    if state.eval_d2_keys is not None and state.eval_d2_keys.numel() > 0
                    else torch.zeros(
                        state.pair_keys.numel(), dtype=torch.bool, device=self.device
                    )
                )
                need_idx = torch.where((~already) & (state.pair_s1 >= tau_k))[0]
                if need_idx.numel() > 0:
                    if int(need_idx.numel()) <= state.max_wave_width:
                        state.is_final_wave = True
                    self._schedule_d2_subset_wave(
                        group,
                        need_idx,
                        req_to_token=req_to_token,
                        resize_rows_fn=resize_rows_fn,
                        stash_tokens_fn=stash_tokens_fn,
                    )
                    return False
            return self._finalize_group(group)

        # Standard cross-level flow for n < B under either normalization:
        if self.config.legal_renorm:
            self._collapse_unary_d2_pairs(state)

        tau_k = self._current_tau_k(state)
        tau_d1_eff = max(tau_k, self._current_tau_d1(state))

        # Case 1: No certified leaves yet -> run initial D2 witness probe right away
        # to establish a tight exact lower bound tau_K before checking remaining D1 roots.
        if not state.has_leaves():
            if state.pair_s1 is not None and state.pair_s1.numel() > 0:
                self._schedule_d2_probe_wave(
                    group,
                    req_to_token=req_to_token,
                    resize_rows_fn=resize_rows_fn,
                    stash_tokens_fn=stash_tokens_fn,
                    tau_k=tau_k,
                )
                return False
            if state.pending_d1_s0 is not None and state.pending_d1_s0.numel() > 0:
                return self._schedule_residual_d1_chunk(
                    group,
                    tau_k=tau_d1_eff,
                    resize_rows_fn=resize_rows_fn,
                    stash_tokens_fn=stash_tokens_fn,
                )
            return self._finalize_group(group)

        # Case 2: Exact Theorem 1 Dual Certificate check!
        # (A) Check remaining D1 roots with s0 >= max(tau_K, tau_B^(1)).
        rem_d1_count = 0
        if state.pending_d1_s0 is not None and state.pending_d1_s0.numel() > 0:
            rem_d1_count = int((state.pending_d1_s0 >= tau_d1_eff).sum().item())
        if rem_d1_count > 0:
            return self._schedule_residual_d1_chunk(
                group,
                tau_k=tau_d1_eff,
                resize_rows_fn=resize_rows_fn,
                stash_tokens_fn=stash_tokens_fn,
            )

        # (B) All D1 roots with s0 >= tau_d1_eff are evaluated! Check unevaluated D2 pairs.
        if state.pair_s1 is not None and state.pair_s1.numel() > 0:
            already = (
                _sorted_membership(state.pair_keys, state.eval_d2_keys)
                if state.eval_d2_keys is not None and state.eval_d2_keys.numel() > 0
                else torch.zeros(
                    state.pair_keys.numel(), dtype=torch.bool, device=self.device
                )
            )
            need_d2 = (~already) & (state.pair_s1 >= tau_k)
            need_idx = torch.where(need_d2)[0]
            if need_idx.numel() > 0:
                self._schedule_d2_subset_wave(
                    group,
                    need_idx,
                    req_to_token=req_to_token,
                    resize_rows_fn=resize_rows_fn,
                    stash_tokens_fn=stash_tokens_fn,
                )
                return False

        # Both certificates satisfied: 100% mathematically lossless convergence!
        return self._finalize_group(group)

    def _schedule_residual_d1_chunk(
        self,
        group: BeamGroup,
        *,
        tau_k: float,
        resize_rows_fn,
        stash_tokens_fn,
    ) -> bool:
        state = group.trispec
        assert state is not None
        assert state.pending_d1_s0 is not None and state.pending_d1_c0 is not None
        need_mask = state.pending_d1_s0 >= tau_k
        need_idx = torch.where(need_mask)[0]
        if need_idx.numel() == 0:
            return self._finalize_group(group)
        take = min(int(need_idx.numel()), state.max_wave_width)
        pick = need_idx[:take]
        wave_c0 = state.pending_d1_c0[pick]
        wave_s0 = state.pending_d1_s0[pick]

        keep_mask = torch.ones(
            state.pending_d1_s0.numel(), dtype=torch.bool, device=self.device
        )
        keep_mask[pick] = False
        state.pending_d1_c0 = state.pending_d1_c0[keep_mask]
        state.pending_d1_s0 = state.pending_d1_s0[keep_mask]

        self._schedule_d1_wave(
            group,
            wave_c0,
            wave_s0,
            resize_rows_fn=resize_rows_fn,
            stash_tokens_fn=stash_tokens_fn,
        )
        return False

    def _schedule_d1_wave(
        self,
        group: BeamGroup,
        wave_c0: torch.Tensor,
        wave_s0: torch.Tensor,
        *,
        resize_rows_fn,
        stash_tokens_fn,
    ) -> None:
        state = group.trispec
        assert state is not None
        real_n = int(wave_c0.numel())
        assert real_n >= 1
        # Shared-context beam attention requires num_members >= 1 (wave_w >= 2).
        if real_n == 1:
            pad_c0 = wave_c0.expand(2).contiguous()
            wave_w = 2
        else:
            pad_c0 = wave_c0
            wave_w = real_n

        resize_rows_fn(group, wave_w)
        state.active_depth = 1
        state.target_pre_decode_seq_len = state.prompt_len
        state.wave_real_count = real_n
        state.wave_width = wave_w
        state.wave_c0_codes = wave_c0
        state.wave_s0_scores = wave_s0
        state.wave_prefix_codes = pad_c0.unsqueeze(1)

        if group.leader is not None:
            group.leader.kv.set_row_len(state.prompt_len)
        stash_tokens_fn(group.all_rows, pad_c0 + self.token_start_d0)

    def _schedule_d2_probe_wave(
        self,
        group: BeamGroup,
        *,
        req_to_token: torch.Tensor,
        resize_rows_fn,
        stash_tokens_fn,
        tau_k: float,
    ) -> None:
        state = group.trispec
        assert state is not None
        assert state.pair_s1 is not None and state.pair_keys is not None

        already = (
            _sorted_membership(state.pair_keys, state.eval_d2_keys)
            if state.eval_d2_keys is not None and state.eval_d2_keys.numel() > 0
            else torch.zeros(
                state.pair_keys.numel(), dtype=torch.bool, device=self.device
            )
        )
        avail_idx = torch.where((~already) & (state.pair_s1 >= tau_k))[0]
        n_avail = int(avail_idx.numel())
        cap = min(state.max_wave_width, n_avail)

        if self.config.d2_chunk_width is not None:
            m2 = max(2, min(int(self.config.d2_chunk_width), cap))
            v2 = None
        else:
            sub_keys = state.pair_keys[avail_idx]
            sub_s1 = state.pair_s1[avail_idx]
            v2 = self.drafter.score_d2_witness(sub_keys, sub_s1)
            k_est = min(state.top_k, n_avail)
            tau2_raw_t = v2.topk(k_est).values[-1]
            tau2_cal_t = tau2_raw_t + self.drafter.tau2_bias_ema
            n2_est_t = (sub_s1 >= (tau2_cal_t - self.config.d2_margin_nats)).sum()
            tau2_raw_val, n2_est_f = torch.stack(
                (tau2_raw_t, n2_est_t.to(torch.float32))
            ).tolist()
            state.tau2_pred_raw = float(tau2_raw_val)
            n2_est = int(n2_est_f)
            floor_m2 = min(max(128, 2 * state.top_k), cap)
            m2 = _snap_wave_width(max(n2_est, floor_m2), cap, min_width=2)

        if m2 >= n_avail:
            pick = avail_idx
        else:
            if v2 is None:
                sub_keys = state.pair_keys[avail_idx]
                sub_s1 = state.pair_s1[avail_idx]
                v2 = self.drafter.score_d2_witness(sub_keys, sub_s1)
            n_anc = max(1, int(round(m2 * self.config.anchor_frac_d2)))
            n_wit = m2 - n_anc
            anc_local = torch.arange(n_anc, dtype=torch.int64, device=self.device)
            if n_wit > 0:
                v_rem = v2.clone()
                v_rem[:n_anc] = float("-inf")
                wit_local = v_rem.topk(n_wit).indices
                local_sel = torch.cat((anc_local, wit_local), dim=0)
            else:
                local_sel = anc_local
            pick = avail_idx[local_sel]

        self._schedule_d2_wave(
            group,
            pick,
            req_to_token=req_to_token,
            resize_rows_fn=resize_rows_fn,
            stash_tokens_fn=stash_tokens_fn,
        )

    def _schedule_d2_subset_wave(
        self,
        group: BeamGroup,
        need_idx: torch.Tensor,
        *,
        req_to_token: torch.Tensor,
        resize_rows_fn,
        stash_tokens_fn,
    ) -> None:
        state = group.trispec
        assert state is not None
        n_need = int(need_idx.numel())
        if n_need <= state.max_wave_width:
            pick = need_idx
        else:
            # Priority-certified D2 chunking when large residual remains.
            sub_keys = state.pair_keys[need_idx]
            sub_s1 = state.pair_s1[need_idx]
            v2 = self.drafter.score_d2_witness(sub_keys, sub_s1)
            m2 = state.max_wave_width
            n_anc = max(1, int(round(m2 * self.config.anchor_frac_d2)))
            n_wit = m2 - n_anc
            anc_local = torch.arange(n_anc, dtype=torch.int64, device=self.device)
            v_rem = v2.clone()
            v_rem[:n_anc] = float("-inf")
            wit_local = v_rem.topk(n_wit).indices
            pick = need_idx[torch.cat((anc_local, wit_local), dim=0)]
        self._schedule_d2_wave(
            group,
            pick,
            req_to_token=req_to_token,
            resize_rows_fn=resize_rows_fn,
            stash_tokens_fn=stash_tokens_fn,
        )

    def _schedule_d2_wave(
        self,
        group: BeamGroup,
        pair_indices: torch.Tensor,
        *,
        req_to_token: torch.Tensor,
        resize_rows_fn,
        stash_tokens_fn,
    ) -> None:
        state = group.trispec
        assert state is not None
        p_c0 = state.pair_c0[pair_indices]
        p_c1 = state.pair_c1[pair_indices]
        p_keys = state.pair_keys[pair_indices]
        p_s1 = state.pair_s1[pair_indices]
        p_slots = state.pair_d1_slot[pair_indices]

        real_n = int(p_c0.numel())
        assert real_n >= 1
        if real_n == 1:
            pad_c0 = p_c0.expand(2).contiguous()
            pad_c1 = p_c1.expand(2).contiguous()
            pad_slots = p_slots.expand(2).contiguous()
            wave_w = 2
        else:
            pad_c0 = p_c0
            pad_c1 = p_c1
            pad_slots = p_slots
            wave_w = real_n

        resize_rows_fn(group, wave_w)
        # Map every active row's depth-1 KV slot to its exact parent c0 KV slot.
        req_to_token[group.all_rows, state.prompt_len] = pad_slots

        state.active_depth = 2
        state.target_pre_decode_seq_len = state.prompt_len + 1
        state.wave_real_count = real_n
        state.wave_width = wave_w
        state.wave_pair_c0 = p_c0
        state.wave_pair_c1 = p_c1
        state.wave_pair_keys = p_keys
        state.wave_pair_s1 = p_s1
        state.wave_prefix_codes = torch.stack((pad_c0, pad_c1), dim=1)

        if group.leader is not None:
            group.leader.kv.set_row_len(state.prompt_len + 1)
        stash_tokens_fn(group.all_rows, pad_c1 + self.token_start_d1)

    def _finalize_group(self, group: BeamGroup) -> bool:
        """Materialize exact top-K BeamResults and update OnlineBayes EMA."""
        state = group.trispec
        assert state is not None

        # Lock-free GPU online Empirical Bayes update (skip when static full-D1
        # legal-set fast path ran, since Wave 1 width is fixed at B).
        if not state.wide_static_wave1:
            tau_true = self._current_tau_k(state)
            self.drafter.observe_tau_calibration(
                tau_true, state.tau0_pred_raw, state.tau2_pred_raw
            )
            if state.all_root_s0 is not None and state.all_root_s0.numel() > 0:
                tau_d1_true = self._current_tau_d1(state)
                self.drafter.observe_d1_cutoff(
                    state.beam_width, float(state.all_root_s0[0].item()), tau_d1_true
                )
            if (
                state.all_root_c0 is not None
                and state.pair_c0 is not None
                and state.leaf_c0 is not None
            ):
                self.drafter.observe_verified(
                    state.all_root_c0,
                    state.all_root_s0,
                    state.pair_c0,
                    state.pair_keys,
                    state.pair_s1,
                    state.leaf_c0,
                    state.leaf_pair_keys,
                    state.leaf_s2,
                )

        if state.leaf_s2 is not None and state.leaf_s2.numel() > 0:
            k_out = min(state.top_k, int(state.leaf_s2.numel()))
            tokens_gpu = torch.stack(
                (
                    state.leaf_c0[:k_out] + self.token_start_d0,
                    state.leaf_c1[:k_out] + self.token_start_d1,
                    state.leaf_c2[:k_out] + self.token_start_d2,
                ),
                dim=1,
            )
            token_rows = tokens_gpu.tolist()
            cum_logprobs = state.leaf_s2[:k_out].tolist()
            group.final_results = [
                BeamResult(
                    tokens=toks,
                    cum_logprob=cum,
                    beam_score=group.beam_score(cum, 3),
                    matched_token=None,
                )
                for toks, cum in zip(token_rows, cum_logprobs)
            ]
        else:
            group.final_results = []

        group.num_committed = 3
        group.num_generated = 3
        state.launch_done = True
        state.finished = True

        # Update telemetry.
        self.total_requests += 1
        if state.decode_waves <= 2:
            self.two_wave_requests += 1
        self.total_decode_waves += state.decode_waves
        self.total_d1_rows += state.d1_evaluated_count
        self.total_d2_rows += state.d2_evaluated_count
        self.total_stock_equiv_rows += 2 * state.beam_width
        if os.environ.get("SGLANG_BEAM_TRISPEC_TRACE_REQ", "0") == "1":
            tau_dbg = self._current_tau_k(state)
            tau_d1_dbg = max(tau_dbg, self._current_tau_d1(state))
            n1_ex = (
                int((state.all_root_s0 >= tau_d1_dbg).sum().item())
                if state.all_root_s0 is not None
                else -1
            )
            n2_ex = (
                int((state.pair_s1 >= tau_dbg).sum().item())
                if state.pair_s1 is not None
                else -1
            )
            print(
                f"[TriSpec-Req] B={state.beam_width:4d} K={state.top_k:4d} "
                f"waves={state.decode_waves} d1={state.d1_evaluated_count:4d} "
                f"d2={state.d2_evaluated_count:4d} unary={state.d2_unary_collapsed:4d} "
                f"n1_exact={n1_ex:4d} n2_exact={n2_ex:4d} tau={tau_dbg:.3f}",
                flush=True,
            )
        if self._log_stats and (
            self.total_requests <= 5 or self.total_requests % 50 == 0
        ):
            avg_waves = self.total_decode_waves / self.total_requests
            avg_rows = (self.total_d1_rows + self.total_d2_rows) / self.total_requests
            avg_stock = self.total_stock_equiv_rows / self.total_requests
            pct_2w = 100.0 * self.two_wave_requests / self.total_requests
            logger.info(
                "[TriSpec-BB] reqs=%d avg_waves=%.2f (2-wave=%.1f%%) "
                "avg_rows=%.1f vs stock=%.1f (%.2fx row reduction)",
                self.total_requests,
                avg_waves,
                pct_2w,
                avg_rows,
                avg_stock,
                avg_stock / max(avg_rows, 1.0),
            )
        return True

    def free_group_kv(self, group: BeamGroup, storage) -> None:
        """Free all KV slots owned by a TriSpec group (idempotent)."""
        state = group.trispec
        if state is None:
            return
        to_free: List[torch.Tensor] = []
        if state.all_d1_kv_slots:
            to_free.extend(state.all_d1_kv_slots)
            state.all_d1_kv_slots.clear()
        if state.inflight_d2_kv_slots is not None:
            to_free.append(state.inflight_d2_kv_slots)
            state.inflight_d2_kv_slots = None
        if to_free:
            slots = torch.cat(to_free, dim=0).unique()
            if slots.numel() > 0:
                storage.free_tokens(slots)
        state.owned_decode_kv_count = 0
        state.staged = None
        if group.leader is not None:
            group.leader.kv.set_row_len(group.prompt_len)
