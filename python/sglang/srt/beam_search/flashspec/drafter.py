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
"""SID drafters for FlashSpec: zero-training Level0TrieDrafter & EagleSidAttnDrafter.

Both drafters are strictly trie-constrained (0% illegal SIDs):
  - Level0TrieDrafter: training-free, reads SGLang's BeamTrieConstraint masks +
    prompt SID recency + static trie fanout prior. Zero extra parameters.
  - EagleSidAttnDrafter: lightweight 1L or 2L attention drafter reusing SGLang's
    Prompt KV directly from TokenToKVPool (supports BF16 and FP8 E4M3 KV caches;
    keeps Q strictly BF16 for FlashInfer FA2 FP8 KV compatibility).
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn

if TYPE_CHECKING:
    from sglang.srt.beam_search.trie_constraint import BeamTrieConstraint

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DraftD2Proposal:
    """Drafted depth-2 nodes aligned to expanded D1 root slots [0..n1)."""

    parent_d1_idx: torch.Tensor  # [n2] int64 in [0, n1)
    a_codes: torch.Tensor  # [n2] int64 in [0, codebook_size)
    b_codes: torch.Tensor  # [n2] int64 in [0, codebook_size)
    b_token_ids: torch.Tensor  # [n2] int64 vocabulary token IDs for depth 1
    used_eagle: bool = False


class BaseSidDrafter(ABC):
    """Abstract interface for proposing top-n2 legal (a, b) depth-2 tree nodes."""

    @abstractmethod
    def propose_d2(
        self,
        *,
        d1_a_codes: torch.Tensor,  # [n1] int64
        d1_root_scores: torch.Tensor,  # [n1] float32 exact S_0(a)
        n2_budget: int,
        prompt_token_ids: Sequence[int] | None = None,
        h_last: torch.Tensor | None = None,
        prompt_kv_by_layer: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
        root_embed_table: torch.Tensor | None = None,
        lm_head_d1_weight: torch.Tensor | None = None,
    ) -> DraftD2Proposal:
        """Return up to n2_budget legal depth-2 nodes with 0% illegal SIDs."""


class Level0TrieDrafter(BaseSidDrafter):
    """Training-free Trie + Prompt-Recency + Fanout drafter.

    Works out of the box for any trie-conditioned GenRec model in SGLang without
    loading any external draft checkpoint.
    """

    def __init__(
        self,
        trie_constraint: BeamTrieConstraint,
        *,
        recency_boost: float = 1.5,
        fanout_weight: float = 0.25,
    ) -> None:
        self.trie = trie_constraint
        self.config = trie_constraint.config
        self.codebook_size = self.config.codebook_size
        self.token_start = self.config.token_start
        self.recency_boost = recency_boost
        self.fanout_weight = fanout_weight
        self.device = trie_constraint.level1_masks.device

        level1_masks = trie_constraint.level1_masks
        if trie_constraint.level2_masks is not None:
            c_counts = trie_constraint.level2_masks.sum(dim=-1).view(
                self.codebook_size, self.codebook_size
            )
            self._static_prior = torch.log1p(c_counts.float()) * fanout_weight
        elif trie_constraint.level2_sparse is not None:
            sp = trie_constraint.level2_sparse
            prior = torch.zeros(
                self.codebook_size * self.codebook_size,
                dtype=torch.float32,
                device=self.device,
            )
            counts = (sp.offsets[1:] - sp.offsets[:-1]).float()
            prior[sp.keys.long()] = torch.log1p(counts) * fanout_weight
            self._static_prior = prior.view(self.codebook_size, self.codebook_size)
        else:
            self._static_prior = torch.zeros(
                (self.codebook_size, self.codebook_size),
                dtype=torch.float32,
                device=self.device,
            )
        self._static_prior = self._static_prior.masked_fill(
            ~level1_masks, float("-inf")
        )

    def _extract_prompt_pair_boosts(
        self,
        prompt_token_ids: Sequence[int] | None,
    ) -> list[tuple[int, int, float]]:
        if not prompt_token_ids:
            return []
        s0 = self.token_start
        s1 = s0 + self.codebook_size
        s2 = s1 + self.codebook_size
        hits: dict[tuple[int, int], float] = {}
        n = len(prompt_token_ids)
        for i in range(n - 1):
            t0 = prompt_token_ids[i]
            t1 = prompt_token_ids[i + 1]
            if s0 <= t0 < s1 <= t1 < s2:
                a = t0 - s0
                b = t1 - s1
                w = self.recency_boost * (0.5 + 0.5 * (i + 1) / max(n, 1))
                hits[(a, b)] = max(hits.get((a, b), 0.0), w)
        return [(a, b, w) for (a, b), w in hits.items()]

    def propose_d2(
        self,
        *,
        d1_a_codes: torch.Tensor,
        d1_root_scores: torch.Tensor,
        n2_budget: int,
        prompt_token_ids: Sequence[int] | None = None,
        h_last: torch.Tensor | None = None,
        prompt_kv_by_layer: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
        root_embed_table: torch.Tensor | None = None,
        lm_head_d1_weight: torch.Tensor | None = None,
    ) -> DraftD2Proposal:
        device = d1_a_codes.device
        n1 = int(d1_a_codes.numel())
        if n1 == 0 or n2_budget <= 0:
            empty = torch.empty(0, dtype=torch.int64, device=device)
            return DraftD2Proposal(empty, empty, empty, empty)

        scores = self._static_prior[d1_a_codes].clone()
        scores = scores + d1_root_scores.float().unsqueeze(1)

        boosts = self._extract_prompt_pair_boosts(prompt_token_ids)
        if boosts:
            a_to_row = {int(a): idx for idx, a in enumerate(d1_a_codes.tolist())}
            rows_b, cols_b, vals_b = [], [], []
            for a, b, w in boosts:
                row = a_to_row.get(a)
                if row is not None:
                    rows_b.append(row)
                    cols_b.append(b)
                    vals_b.append(w)
            if rows_b:
                r_t = torch.tensor(rows_b, dtype=torch.int64, device=device)
                c_t = torch.tensor(cols_b, dtype=torch.int64, device=device)
                v_t = torch.tensor(vals_b, dtype=torch.float32, device=device)
                valid_hit = torch.isfinite(scores[r_t, c_t])
                scores[r_t[valid_hit], c_t[valid_hit]] += v_t[valid_hit]

        flat = scores.reshape(-1)
        finite_count = int(torch.isfinite(flat).sum().item())
        take = min(n2_budget, finite_count)
        if take == 0:
            empty = torch.empty(0, dtype=torch.int64, device=device)
            return DraftD2Proposal(empty, empty, empty, empty)

        _, top_flat = torch.topk(flat, take, largest=True, sorted=True)
        parent_idx = top_flat // self.codebook_size
        b_codes = top_flat % self.codebook_size
        a_codes = d1_a_codes[parent_idx]
        b_token_ids = b_codes + self.config.token_start_for_depth(1)
        return DraftD2Proposal(
            parent_d1_idx=parent_idx,
            a_codes=a_codes,
            b_codes=b_codes,
            b_token_ids=b_token_ids,
        )


def _apply_rope_single_pos(
    q: torch.Tensor,
    pos: int,
    rope_theta: float = 1_000_000.0,
) -> torch.Tensor:
    head_dim = q.shape[-1]
    half = head_dim // 2
    inv_freq = 1.0 / (
        rope_theta
        ** (torch.arange(0, half, device=q.device, dtype=torch.float32) / half)
    )
    angles = float(pos) * inv_freq
    cos = angles.cos().to(q.dtype)[None, None, :]
    sin = angles.sin().to(q.dtype)[None, None, :]
    q1, q2 = q[..., :half], q[..., half:]
    return torch.cat([q1 * cos - q2 * sin, q2 * cos + q1 * sin], dim=-1)


class _EagleAttnDraftBlock(nn.Module):
    """Exact 1-block KV-reusing attention + SwiGLU MLP matching trained checkpoints."""

    def __init__(
        self,
        hidden_size: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        mlp_rank: int = 1024,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim

        self.in_ln = nn.RMSNorm(hidden_size)
        self.q_proj = nn.Linear(hidden_size, num_q_heads * head_dim, bias=False)
        self.q_norm = nn.RMSNorm(head_dim)
        self.o_proj = nn.Linear(num_q_heads * head_dim, hidden_size, bias=False)
        self.post_ln = nn.RMSNorm(hidden_size)
        self.gate_up = nn.Linear(hidden_size, 2 * mlp_rank, bias=False)
        self.down_proj = nn.Linear(mlp_rank, hidden_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,  # [n1, hidden_size]
        pk: torch.Tensor,  # [P, H_kv, D] (bfloat16 or float8_e4m3fn)
        pv: torch.Tensor,  # [P, H_kv, D]
        rope_theta: float = 1_000_000.0,
    ) -> torch.Tensor:
        dtype = self.q_proj.weight.dtype
        xn = self.in_ln(x)
        q = self.q_norm(self.q_proj(xn).view(-1, self.num_q_heads, self.head_dim))
        pos = int(pk.shape[0])
        # Keep Q strictly bfloat16 for FlashInfer FA2 FP8-KV compatibility.
        q = _apply_rope_single_pos(q, pos, rope_theta=rope_theta).to(torch.bfloat16)

        if q.is_cuda:
            try:
                import flashinfer as fi

                k_arg = pk.contiguous()
                v_arg = pv.contiguous()
                att = fi.single_prefill_with_kv_cache(
                    q, k_arg, v_arg, causal=False, backend="fa2"
                ).to(dtype)
            except (ImportError, RuntimeError, NotImplementedError):
                q_sdpa = q.transpose(0, 1).unsqueeze(0)
                k_sdpa = pk.to(torch.bfloat16).transpose(0, 1).unsqueeze(0)
                v_sdpa = pv.to(torch.bfloat16).transpose(0, 1).unsqueeze(0)
                att = (
                    F.scaled_dot_product_attention(
                        q_sdpa, k_sdpa, v_sdpa, enable_gqa=True
                    )
                    .squeeze(0)
                    .transpose(0, 1)
                    .contiguous()
                    .to(dtype)
                )
        else:
            q_sdpa = q.transpose(0, 1).unsqueeze(0)
            k_sdpa = pk.to(torch.bfloat16).transpose(0, 1).unsqueeze(0)
            v_sdpa = pv.to(torch.bfloat16).transpose(0, 1).unsqueeze(0)
            att = (
                F.scaled_dot_product_attention(q_sdpa, k_sdpa, v_sdpa, enable_gqa=True)
                .squeeze(0)
                .transpose(0, 1)
                .contiguous()
                .to(dtype)
            )

        x = x + self.o_proj(att.reshape(-1, self.num_q_heads * self.head_dim))
        g, up = self.gate_up(self.post_ln(x)).chunk(2, dim=-1)
        x = x + self.down_proj(F.silu(g) * up)
        return x


class _EagleSidAttnNet(nn.Module):
    """Exact 1L / 2L EagleSidAttn network matching trained checkpoint state_dicts."""

    def __init__(
        self,
        hidden_size: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        mlp_rank: int = 1024,
        is_2l: bool = False,
    ) -> None:
        super().__init__()
        self.is_2l = is_2l
        self.norm_h = nn.RMSNorm(hidden_size)
        self.norm_e = nn.RMSNorm(hidden_size)
        self.fuse_h = nn.Linear(hidden_size, hidden_size, bias=False)
        self.fuse_e = nn.Linear(hidden_size, hidden_size, bias=False)
        if is_2l:
            self.block1 = _EagleAttnDraftBlock(
                hidden_size, num_q_heads, num_kv_heads, head_dim, mlp_rank
            )
            self.block2 = _EagleAttnDraftBlock(
                hidden_size, num_q_heads, num_kv_heads, head_dim, mlp_rank
            )
        else:
            self.block1 = _EagleAttnDraftBlock(
                hidden_size, num_q_heads, num_kv_heads, head_dim, mlp_rank
            )
            self.block2 = None
        self.out_norm = nn.RMSNorm(hidden_size)
        self.logit_scale = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        self.prompt_hit_weight = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.prior_weight = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

    def load_checkpoint_state_dict(
        self, sd: dict[str, torch.Tensor]
    ) -> tuple[list[str], list[str]]:
        if not self.is_2l and "in_ln.weight" in sd:
            # 1L checkpoints store the single block weights at top level.
            remapped = {}
            block_prefixes = (
                "in_ln.",
                "q_proj.",
                "q_norm.",
                "o_proj.",
                "post_ln.",
                "gate_up.",
                "down_proj.",
            )
            for k, v in sd.items():
                if k.startswith(block_prefixes):
                    remapped[f"block1.{k}"] = v
                else:
                    remapped[k] = v
            sd = remapped
        missing, unexpected = self.load_state_dict(sd, strict=False)
        return list(missing), list(unexpected)


class EagleSidAttnDrafter(BaseSidDrafter):
    """KV-reusing 1-layer or 2-layer EAGLE-style SID drafter.

    Loads trained checkpoints (`sohu-v2_eagle_attn.pt`, `onerec_eagle_attn_2l.pt`)
    and predicts calibrated depth-1 log-probabilities for all n1 roots in < 0.35ms
    while guaranteeing 0% illegal SIDs through SGLang's BeamTrieConstraint masks.
    """

    def __init__(
        self,
        trie_constraint: BeamTrieConstraint,
        *,
        ckpt_path: str,
        hidden_size: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rope_theta: float = 1_000_000.0,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.trie = trie_constraint
        self.config = trie_constraint.config
        self.codebook_size = self.config.codebook_size
        self.device = torch.device(device)
        self.dtype = dtype
        self.rope_theta = rope_theta
        self.fallback_drafter = Level0TrieDrafter(trie_constraint)

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        sd = ckpt.get("state_dict", ckpt)
        mlp_rank = int(ckpt.get("mlp_rank", 1024))
        self.kv_layers: list[int] = list(
            ckpt.get("kv_layers", [ckpt.get("kv_layer", 27)])
        )
        self.is_2l = len(self.kv_layers) >= 2 or any(
            k.startswith("block2.") for k in sd
        )

        self.net = _EagleSidAttnNet(
            hidden_size=hidden_size,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            mlp_rank=mlp_rank,
            is_2l=self.is_2l,
        )
        missing, unexpected = self.net.load_checkpoint_state_dict(sd)
        if missing or unexpected:
            logger.warning(
                "EagleSidAttnDrafter checkpoint mismatch (missing=%s, unexpected=%s)",
                missing,
                unexpected,
            )
        self.net.to(device=self.device, dtype=self.dtype)
        self.net.logit_scale.data = self.net.logit_scale.data.float()
        self.net.eval()
        self._cached_fe: torch.Tensor | None = None
        logger.info(
            "FlashSpec loaded EagleSidAttnDrafter (%s, kv_layers=%s, mlp_rank=%d) from %s",
            "2L" if self.is_2l else "1L",
            self.kv_layers,
            mlp_rank,
            ckpt_path,
        )

    @torch.inference_mode()
    def propose_d2(
        self,
        *,
        d1_a_codes: torch.Tensor,
        d1_root_scores: torch.Tensor,
        n2_budget: int,
        prompt_token_ids: Sequence[int] | None = None,
        h_last: torch.Tensor | None = None,
        prompt_kv_by_layer: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
        root_embed_table: torch.Tensor | None = None,
        lm_head_d1_weight: torch.Tensor | None = None,
    ) -> DraftD2Proposal:
        if (
            h_last is None
            or prompt_kv_by_layer is None
            or root_embed_table is None
            or lm_head_d1_weight is None
            or any(lid not in prompt_kv_by_layer for lid in self.kv_layers)
        ):
            return self.fallback_drafter.propose_d2(
                d1_a_codes=d1_a_codes,
                d1_root_scores=d1_root_scores,
                n2_budget=n2_budget,
                prompt_token_ids=prompt_token_ids,
            )

        device = d1_a_codes.device
        n1 = int(d1_a_codes.numel())
        if n1 == 0 or n2_budget <= 0:
            empty = torch.empty(0, dtype=torch.int64, device=device)
            return DraftD2Proposal(empty, empty, empty, empty)

        if self._cached_fe is None or self._cached_fe.device != self.device:
            self._cached_fe = self.net.fuse_e(
                self.net.norm_e(
                    root_embed_table.to(device=self.device, dtype=self.dtype)
                )
            )

        fh = self.net.fuse_h(
            self.net.norm_h(h_last.view(-1).to(device=self.device, dtype=self.dtype))
        ).unsqueeze(0)
        x = fh + self._cached_fe[d1_a_codes]

        pk1, pv1 = prompt_kv_by_layer[self.kv_layers[0]]
        x = self.net.block1(x, pk1, pv1, rope_theta=self.rope_theta)
        if self.is_2l and self.net.block2 is not None:
            pk2, pv2 = prompt_kv_by_layer[self.kv_layers[1]]
            x = self.net.block2(x, pk2, pv2, rope_theta=self.rope_theta)

        h_hat = self.net.out_norm(x)
        raw_logits = (
            F.linear(h_hat.to(lm_head_d1_weight.dtype), lm_head_d1_weight).float()
            * self.net.logit_scale.float()
        )

        legal_mask = self.trie.level1_masks[d1_a_codes]
        masked = raw_logits.masked_fill(~legal_mask, float("-inf"))
        pred_lp = F.log_softmax(masked, dim=-1)
        pred_s1 = d1_root_scores.float().unsqueeze(1) + pred_lp
        pred_s1 = pred_s1.masked_fill(~legal_mask, float("-inf"))

        flat = pred_s1.reshape(-1)
        finite_count = int(torch.isfinite(flat).sum().item())
        take = min(n2_budget, finite_count)
        if take == 0:
            empty = torch.empty(0, dtype=torch.int64, device=device)
            return DraftD2Proposal(empty, empty, empty, empty)

        _, top_flat = torch.topk(flat, take, largest=True, sorted=True)
        parent_idx = top_flat // self.codebook_size
        b_codes = top_flat % self.codebook_size
        a_codes = d1_a_codes[parent_idx]
        b_token_ids = b_codes + self.config.token_start_for_depth(1)
        return DraftD2Proposal(
            used_eagle=True,
            parent_d1_idx=parent_idx,
            a_codes=a_codes,
            b_codes=b_codes,
            b_token_ids=b_token_ids,
        )
