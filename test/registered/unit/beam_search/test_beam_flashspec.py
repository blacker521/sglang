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
"""Unit & GPU kernel tests for FlashSpec beam speculative decoding."""

from __future__ import annotations

import os
import random
import unittest
from fractions import Fraction
from types import SimpleNamespace

import torch
from sglang.srt.beam_search.beam_group import (
    BeamGroup,
    BeamGroupState,
    SpecFinalSelect,
)
from sglang.srt.beam_search.flashspec.config import (
    FlashSpecConfig,
    FlashSpecStats,
    select_tree_budget,
)
from sglang.srt.beam_search.flashspec.drafter import (
    EagleSidAttnDrafter,
    Level0TrieDrafter,
)
from sglang.srt.beam_search.flashspec.tree_attention import build_tree_suffix_layout
from sglang.srt.beam_search.flashspec.verifier import (
    verify_l3_exact,
    verify_l3_exact_rational,
    verify_l4_exact,
    verify_l4_exact_rational,
)
from sglang.srt.beam_search.trie_config import TrieOutputHeadConfig
from sglang.srt.beam_search.trie_constraint import BeamTrieConstraint
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=50, stage="base-b", runner_config="1-gpu-small")


def _make_synthetic_trie(
    codebook_size: int = 32,
    token_start: int = 1000,
    device: str = "cpu",
) -> BeamTrieConstraint:
    rng = random.Random(42)
    root_mask = torch.zeros(codebook_size, dtype=torch.bool)
    level1_masks = torch.zeros((codebook_size, codebook_size), dtype=torch.bool)
    level2_masks = torch.zeros(
        (codebook_size * codebook_size, codebook_size), dtype=torch.bool
    )

    valid_roots = list(range(0, codebook_size, 2))
    for a in valid_roots:
        root_mask[a] = True
        bs = sorted(rng.sample(range(codebook_size), 6))
        for b in bs:
            level1_masks[a, b] = True
            cs = sorted(rng.sample(range(codebook_size), 5))
            level2_masks[a * codebook_size + b, cs] = True

    cfg = TrieOutputHeadConfig(
        tensor_path="",
        token_start=token_start,
        codebook_size=codebook_size,
        num_codebooks=3,
    )
    return BeamTrieConstraint(
        config=cfg,
        root_mask=root_mask.to(device),
        level1_masks=level1_masks.to(device),
        level2_masks=level2_masks.to(device),
        level2_sparse=None,
        level_cardinalities=(
            int(root_mask.sum()),
            int(level1_masks.sum()),
            int(level2_masks.sum()),
        ),
    )


class TestFlashSpecConfigAndLifecycle(CustomTestCase):
    def test_env_defaults_and_overrides(self):
        self.assertFalse(envs.SGLANG_ENABLE_BEAM_FLASHSPEC.get())
        self.assertEqual(envs.SGLANG_BEAM_FLASHSPEC_DRAFT_MODE.get(), "level0")
        self.assertEqual(envs.SGLANG_BEAM_FLASHSPEC_SCORING_MODE.get(), "fr-full")
        self.assertEqual(envs.SGLANG_BEAM_FLASHSPEC_SLACK_DELTA.get(), 0.0)
        self.assertFalse(envs.SGLANG_BEAM_FLASHSPEC_STRICT_1PASS.get())

        with (
            envs.SGLANG_ENABLE_BEAM_FLASHSPEC.override(True),
            envs.SGLANG_BEAM_FLASHSPEC_DRAFT_MODE.override("eagle_attn"),
            envs.SGLANG_BEAM_FLASHSPEC_SLACK_DELTA.override(0.25),
            envs.SGLANG_BEAM_FLASHSPEC_MAX_CONCURRENCY.override(4),
            envs.SGLANG_BEAM_FLASHSPEC_SCORING_MODE.override("fr-legal"),
        ):
            cfg = FlashSpecConfig.from_envs()
            self.assertTrue(cfg.enabled)
            self.assertEqual(cfg.draft_mode, "eagle_attn")
            self.assertAlmostEqual(cfg.slack_delta, 0.25)
            self.assertEqual(cfg.max_concurrency, 4)
            self.assertEqual(cfg.scoring_mode, "fr-legal")

    def test_config_validation_rejects_bad_values(self):
        with self.assertRaises(ValueError):
            FlashSpecConfig(draft_mode="invalid")
        with self.assertRaises(ValueError):
            FlashSpecConfig(scoring_mode="bad")
        with self.assertRaises(ValueError):
            FlashSpecConfig(slack_delta=-0.1)
        with self.assertRaises(ValueError):
            FlashSpecConfig(max_concurrency=0)

    def test_cu130_cliff_free_budget_selection(self):
        for is_fp8 in (False, True):
            for bw in (32, 50, 100, 256, 500, 1000):
                b = select_tree_budget(
                    beam_width=bw, num_return=32, available_roots=bw, is_fp8=is_fp8
                )
                self.assertLessEqual(b.bucket_m, 256)
                self.assertEqual(b.n1 + b.n2_cap, b.bucket_m)
                self.assertGreaterEqual(b.n1, min(bw, 32))
                self.assertGreater(b.n2_cap, 0)

    def test_beam_group_spec_final_lifecycle(self):
        group = BeamGroup(
            beam_width=64,
            max_new_tokens=3,
            num_return=4,
            device="cpu",
            device_history=True,
        )
        tokens = torch.tensor(
            [[10, 20, 30], [11, 21, 31], [12, 22, 32], [13, 23, 33]], dtype=torch.int64
        )
        cums = torch.tensor([-0.5, -1.2, -1.8, -2.5], dtype=torch.float32)
        group.advance_spec_final_frontier(SpecFinalSelect(tokens, cums), tick=7)
        self.assertTrue(group.launch_complete())
        # Tick gate holds back future ticks
        self.assertFalse(group.commit_pending(up_to_tick=6))
        self.assertEqual(group.state, BeamGroupState.DECODING)
        # Matching tick finishes immediately without member rows
        self.assertTrue(group.commit_pending(up_to_tick=7))
        self.assertEqual(group.state, BeamGroupState.FINISHED)
        self.assertIsNone(group.member_rows)
        results = group.finalize()
        self.assertEqual(len(results), 4)
        self.assertEqual([r.tokens for r in results], tokens.tolist())
        for r, expected_c in zip(results, cums.tolist()):
            self.assertAlmostEqual(r.cum_logprob, expected_c, places=5)

    def test_route_counters_without_text_speculation(self):
        from sglang.srt.managers.scheduler_components.internal_state import (
            SchedulerInternalStateController,
        )

        coord = SimpleNamespace(flashspec_stats=None)
        scheduler = SimpleNamespace(
            spec_algorithm=SimpleNamespace(is_none=lambda: True), beam_coordinator=coord
        )
        controller = SchedulerInternalStateController(scheduler, False)
        state = {}
        controller._add_speculative(state)
        self.assertNotIn("beam_flashspec", state)
        coord.flashspec_stats = FlashSpecStats(
            spec_requests=2, fallback_requests=4
        ).as_dict()
        controller._add_speculative(state)
        self.assertEqual(state["beam_flashspec"]["spec_requests"], 2)
        self.assertEqual(state["beam_flashspec"]["fallback_requests"], 4)
        self.assertEqual(state["beam_flashspec"]["graph_replays"], 0)
        self.assertEqual(state["beam_flashspec"]["eagle_drafts"], 0)

    def test_stats_dict(self):
        st = FlashSpecStats(spec_requests=4, one_pass_hits=3, fallback_requests=1)
        d = st.as_dict()
        self.assertAlmostEqual(d["one_pass_rate"], 0.75)


class TestFlashSpecVerifiers(CustomTestCase):
    def test_l3_verifier_500_random_trees_against_rational_oracle(self):
        """Theorem 3.1 exactness audit + negative control across 500 random trees."""
        rng = random.Random(2026)
        certified_count = 0
        for _ in range(500):
            beam_width = rng.choice([6, 8, 12])
            k = rng.choice([2, 3, 4])
            n_roots = beam_width + 3
            n1 = rng.randint(max(2, k), beam_width)

            # Negative rational log-probs <= 0
            root_lp = {a: Fraction(-rng.randint(1, 50), 10) for a in range(n_roots)}
            ordered_roots = sorted(root_lp.items(), key=lambda kv: (-kv[1], kv[0]))[
                :beam_width
            ]
            expanded_roots = [a for a, _ in ordered_roots[:n1]]
            unexpanded_roots = [a for a, _ in ordered_roots[n1:]]

            d1_lp = {}
            d2_lp = {}
            for a, _ in ordered_roots:
                for b in range(rng.randint(2, 4)):
                    d1_lp[(a, b)] = Fraction(-rng.randint(1, 40), 10)
                    for c in range(rng.randint(2, 3)):
                        d2_lp[(a, b, c)] = Fraction(-rng.randint(1, 40), 10)

            # Exact width-B serial beam ground truth
            all_pairs = sorted(
                [((a, b), root_lp[a] + lp) for (a, b), lp in d1_lp.items()],
                key=lambda kv: (-kv[1], kv[0]),
            )[:beam_width]
            gt_leaves = []
            for (a, b), s1 in all_pairs:
                for (aa, bb, c), lp2 in d2_lp.items():
                    if aa == a and bb == b:
                        gt_leaves.append(((a, b, c), s1 + lp2))
            gt_leaves.sort(key=lambda kv: (-kv[1], kv[0]))
            gt_topk_scores = [s for _, s in gt_leaves[:k]]

            # Draft a random subset of expanded pairs
            exp_pairs = sorted(
                [
                    ((a, b), root_lp[a] + lp)
                    for (a, b), lp in d1_lp.items()
                    if a in set(expanded_roots)
                ],
                key=lambda kv: (-kv[1], kv[0]),
            )[:beam_width]
            n_draft = rng.randint(1, len(exp_pairs))
            drafted_pairs = [p for p, _ in exp_pairs[:n_draft]]

            cert_r, miss_d1_r, miss_d2_r, leaves_r = verify_l3_exact_rational(
                root_lp,
                d1_lp,
                d2_lp,
                expanded_roots=expanded_roots,
                drafted_pairs=drafted_pairs,
                beam_width=beam_width,
                k=k,
            )

            # Compare torch tensor implementation against rational oracle
            drafted_set = set(drafted_pairs)
            eval_leaves = []
            for (a, b), s1 in exp_pairs:
                if (a, b) in drafted_set:
                    for (aa, bb, c), lp2 in d2_lp.items():
                        if aa == a and bb == b:
                            eval_leaves.append(float(s1 + lp2))

            res_t = verify_l3_exact(
                unexpanded_root_scores=torch.tensor(
                    [float(root_lp[a]) for a in unexpanded_roots], dtype=torch.float32
                ),
                unexpanded_root_indices=torch.tensor(
                    unexpanded_roots, dtype=torch.int64
                ),
                beam_pair_scores=torch.tensor(
                    [float(s) for _, s in exp_pairs], dtype=torch.float32
                ),
                beam_pair_drafted=torch.tensor(
                    [p in drafted_set for p, _ in exp_pairs], dtype=torch.bool
                ),
                evaluated_leaf_scores=torch.tensor(eval_leaves, dtype=torch.float32),
                k=k,
                delta=0.0,
            )
            self.assertEqual(res_t.certified, cert_r)
            self.assertEqual(res_t.missing_d1_roots, miss_d1_r)
            self.assertEqual(
                [exp_pairs[i][0] for i in res_t.missing_d2_pairs], miss_d2_r
            )

            if cert_r:
                certified_count += 1
                self.assertEqual([s for _, s in leaves_r[:k]], gt_topk_scores)

        self.assertGreater(certified_count, 50)

    def test_l3_negative_control_detects_missing_winner(self):
        """An undrafted pair whose prefix beats tau_K MUST be flagged uncertified."""
        res = verify_l3_exact(
            unexpanded_root_scores=torch.tensor([-5.0]),
            unexpanded_root_indices=torch.tensor([3]),
            beam_pair_scores=torch.tensor([-0.2, -0.3, -1.5]),
            beam_pair_drafted=torch.tensor([True, False, True]),
            evaluated_leaf_scores=torch.tensor([-0.6, -1.8, -2.0]),
            k=2,
            delta=0.0,
        )
        self.assertFalse(res.certified)
        self.assertEqual(res.missing_d1_roots, [])
        self.assertEqual(res.missing_d2_pairs, [1])  # -0.3 > tau_2 (-1.8)

    def test_l4_verifier_200_random_trees_against_rational_oracle(self):
        rng = random.Random(4096)
        certified = 0
        for _ in range(200):
            bw = 6
            k = 3
            n1 = rng.randint(3, bw)
            root_lp = {a: Fraction(-rng.randint(1, 30), 10) for a in range(bw)}
            ordered_roots = sorted(root_lp.items(), key=lambda kv: (-kv[1], kv[0]))
            expanded_roots = [a for a, _ in ordered_roots[:n1]]
            unexpanded_roots = [a for a, _ in ordered_roots[n1:]]

            d1_lp, d2_lp, d3_lp = {}, {}, {}
            for a, _ in ordered_roots:
                for b in range(2):
                    d1_lp[(a, b)] = Fraction(-rng.randint(1, 25), 10)
                    for c in range(2):
                        d2_lp[(a, b, c)] = Fraction(-rng.randint(1, 25), 10)
                        for d in range(2):
                            d3_lp[(a, b, c, d)] = Fraction(-rng.randint(1, 25), 10)

            exp_d2 = sorted(
                [
                    ((a, b), root_lp[a] + lp)
                    for (a, b), lp in d1_lp.items()
                    if a in set(expanded_roots)
                ],
                key=lambda kv: (-kv[1], kv[0]),
            )[:bw]
            draft_d2 = [p for p, _ in exp_d2[: rng.randint(2, len(exp_d2))]]
            draft_d2_set = set(draft_d2)
            d2_map = dict(exp_d2)

            exp_d3 = sorted(
                [
                    ((a, b, c), d2_map[(a, b)] + lp)
                    for (a, b, c), lp in d2_lp.items()
                    if (a, b) in draft_d2_set
                ],
                key=lambda kv: (-kv[1], kv[0]),
            )[:bw]
            draft_d3 = [t for t, _ in exp_d3[: rng.randint(2, len(exp_d3))]]
            draft_d3_set = set(draft_d3)

            cert_r, m1_r, m2_r, m3_r, _ = verify_l4_exact_rational(
                root_lp,
                d1_lp,
                d2_lp,
                d3_lp,
                expanded_roots=expanded_roots,
                drafted_d2=draft_d2,
                drafted_d3=draft_d3,
                beam_width=bw,
                k=k,
            )

            eval_leaves = [
                float(s3 + lp)
                for (a, b, c), s3 in exp_d3
                if (a, b, c) in draft_d3_set
                for (aa, bb, cc, _d), lp in d3_lp.items()
                if (aa, bb, cc) == (a, b, c)
            ]
            res_t = verify_l4_exact(
                unexpanded_root_scores=torch.tensor(
                    [float(root_lp[a]) for a in unexpanded_roots], dtype=torch.float32
                ),
                unexpanded_root_indices=torch.tensor(
                    unexpanded_roots, dtype=torch.int64
                ),
                beam_d2_scores=torch.tensor(
                    [float(s) for _, s in exp_d2], dtype=torch.float32
                ),
                beam_d2_drafted=torch.tensor(
                    [p in draft_d2_set for p, _ in exp_d2], dtype=torch.bool
                ),
                beam_d3_scores=torch.tensor(
                    [float(s) for _, s in exp_d3], dtype=torch.float32
                ),
                beam_d3_drafted=torch.tensor(
                    [t in draft_d3_set for t, _ in exp_d3], dtype=torch.bool
                ),
                evaluated_leaf_scores=torch.tensor(eval_leaves, dtype=torch.float32),
                k=k,
            )
            self.assertEqual(res_t.certified, cert_r)
            self.assertEqual(res_t.missing_d1_roots, m1_r)
            self.assertEqual([exp_d2[i][0] for i in res_t.missing_d2_pairs], m2_r)
            self.assertEqual([exp_d3[i][0] for i in res_t.missing_d3_triples], m3_r)
            if cert_r:
                certified += 1
        self.assertGreater(certified, 10)


class TestLevel0Drafter(CustomTestCase):
    def test_zero_illegal_and_prompt_recency_boost(self):
        trie = _make_synthetic_trie(codebook_size=32, token_start=1000, device="cpu")
        drafter = Level0TrieDrafter(trie, recency_boost=4.0, fanout_weight=0.1)

        valid_roots = torch.nonzero(trie.root_mask, as_tuple=False).squeeze(-1)[:8]
        root_scores = torch.linspace(-0.5, -2.0, len(valid_roots))

        # Pick a valid (a, b) pair under root[3] and inject it at the end of prompt.
        target_a = int(valid_roots[3].item())
        target_b = int(
            torch.nonzero(trie.level1_masks[target_a], as_tuple=False)[-1].item()
        )
        prompt_ids = [10, 20, 1000 + target_a, 1032 + target_b]

        prop = drafter.propose_d2(
            d1_a_codes=valid_roots,
            d1_root_scores=root_scores,
            n2_budget=24,
            prompt_token_ids=prompt_ids,
        )
        self.assertEqual(prop.a_codes.numel(), 24)
        # 0% illegal SIDs
        self.assertTrue(
            bool(trie.level1_masks[prop.a_codes, prop.b_codes].all().item())
        )
        # Prompt-recency hit is boosted to rank 0
        self.assertEqual(int(prop.a_codes[0].item()), target_a)
        self.assertEqual(int(prop.b_codes[0].item()), target_b)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestFlashSpecGpuKernels(CustomTestCase):
    def _reference_tree_sdpa(
        self,
        q: torch.Tensor,  # [M, H_q, D]
        k_buf: torch.Tensor,  # [slots, H_kv, D]
        v_buf: torch.Tensor,
        prompt_slots: torch.Tensor,  # [P]
        suffix_rows: list[list[int]],
        scale: float,
        k_scale: float = 1.0,
        v_scale: float = 1.0,
    ) -> torch.Tensor:
        hq, hkv, _d = q.shape[1], k_buf.shape[1], q.shape[2]
        g = hq // hkv
        outs = []
        p_k = k_buf[prompt_slots].float() * k_scale
        p_v = v_buf[prompt_slots].float() * v_scale
        for row_idx, s_slots in enumerate(suffix_rows):
            s_t = torch.tensor(s_slots, dtype=torch.long, device=q.device)
            k_all = torch.cat(
                [p_k, k_buf[s_t].float() * k_scale], dim=0
            )  # [L, H_kv, D]
            v_all = torch.cat([p_v, v_buf[s_t].float() * v_scale], dim=0)
            k_exp = k_all.repeat_interleave(g, dim=1)
            v_exp = v_all.repeat_interleave(g, dim=1)
            qi = q[row_idx].float()  # [H_q, D]
            logits = torch.einsum("hd,lhd->hl", qi, k_exp) * scale
            probs = torch.softmax(logits, dim=-1)
            outs.append(torch.einsum("hl,lhd->hd", probs, v_exp))
        return torch.stack(outs, dim=0)

    def test_patched_triton_variable_width_mixed_depth_tree(self):
        """Verify 3-line per-row decode_len patch on [D1(32)|D2(64)|D3(32)] (default & stream-K)."""
        from sglang.kernels.ops.attention.beam_shared_context_variable_width import (
            pack_layout,
            shared_context_attention_variable_width,
            split_layout,
        )
        from sglang.kernels.ops.attention.beam_shared_context_variable_width_stream_k import (
            build_stream_k_plan,
            shared_context_attention_variable_width_stream_k,
            work_units,
        )

        torch.manual_seed(7)
        device = "cuda"
        hq, hkv, d = 16, 8, 128
        P = 192
        n1, n2, n3 = 32, 64, 32
        M = n1 + n2 + n3
        total_slots = P + M + 64
        k_buf = (
            torch.randn((total_slots, hkv, d), device=device, dtype=torch.bfloat16)
            * 0.25
        )
        v_buf = (
            torch.randn((total_slots, hkv, d), device=device, dtype=torch.bfloat16)
            * 0.25
        )
        q = torch.randn((M, hq, d), device=device, dtype=torch.bfloat16) * 0.25

        req_to_token = torch.zeros((M, P + 4), dtype=torch.int32, device=device)
        prompt_slots = torch.arange(P, dtype=torch.int32, device=device)
        req_to_token[:, :P] = prompt_slots
        d1_slots = torch.arange(P, P + n1, dtype=torch.int32, device=device)
        d2_slots = torch.arange(P + n1, P + n1 + n2, dtype=torch.int32, device=device)
        d3_slots = torch.arange(P + n1 + n2, P + M, dtype=torch.int32, device=device)

        suffix_rows: list[list[int]] = []
        seq_lens = torch.zeros(M, dtype=torch.int32, device=device)
        for i in range(n1):
            req_to_token[i, P] = d1_slots[i]
            seq_lens[i] = P + 1
            suffix_rows.append([int(d1_slots[i])])
        for j in range(n2):
            p1 = j % n1
            req_to_token[n1 + j, P] = d1_slots[p1]
            req_to_token[n1 + j, P + 1] = d2_slots[j]
            seq_lens[n1 + j] = P + 2
            suffix_rows.append([int(d1_slots[p1]), int(d2_slots[j])])
        for k_idx in range(n3):
            p2 = k_idx % n2
            p1 = p2 % n1
            req_to_token[n1 + n2 + k_idx, P] = d1_slots[p1]
            req_to_token[n1 + n2 + k_idx, P + 1] = d2_slots[p2]
            req_to_token[n1 + n2 + k_idx, P + 2] = d3_slots[k_idx]
            seq_lens[n1 + n2 + k_idx] = P + 3
            suffix_rows.append(
                [int(d1_slots[p1]), int(d2_slots[p2]), int(d3_slots[k_idx])]
            )

        scale = d**-0.5
        ref = self._reference_tree_sdpa(
            q, k_buf, v_buf, prompt_slots.long(), suffix_rows, scale
        )
        req_pool_indices = torch.arange(M, dtype=torch.int32, device=device)

        # 1) Default variable-width kernel
        layout = torch.from_numpy(
            pack_layout(
                num_rows=M,
                leader_rows=[0],
                first_member_rows=[1],
                num_members=[M - 1],
                prompt_lens=[P],
                first_beams=[0],
            )
        ).to(device)
        parts = split_layout(layout, plan_len=0)
        out_def = shared_context_attention_variable_width(
            q,
            k_buf,
            v_buf,
            req_to_token,
            req_pool_indices,
            seq_lens,
            parts.tile_count,
            parts.row_count,
            parts.tiles,
            softmax_scale=scale,
        )
        self.assertFalse(bool(torch.isnan(out_def).any().item()))
        self.assertLess(float((out_def.float() - ref).abs().max().item()), 3e-3)

        # 2) Stream-K kernel (forces arbitrary work-unit splits across prompt & decode steps!)
        num_ctas = 64
        plan = build_stream_k_plan(
            work_units_per_tile=[work_units(prompt_len=P, decode_len=3)],
            q_heads=hq,
            num_ctas=num_ctas,
        )
        layout_sk = torch.from_numpy(
            pack_layout(
                num_rows=M,
                leader_rows=[0],
                first_member_rows=[1],
                num_members=[M - 1],
                prompt_lens=[P],
                first_beams=[0],
                plan=plan,
            )
        ).to(device)
        parts_sk = split_layout(layout_sk, plan_len=plan.size)
        out_sk = shared_context_attention_variable_width_stream_k(
            q,
            k_buf,
            v_buf,
            req_to_token,
            req_pool_indices,
            seq_lens,
            parts_sk.tile_count,
            parts_sk.row_count,
            parts_sk.tiles,
            parts_sk.plan,
            num_ctas=num_ctas,
            softmax_scale=scale,
        )
        self.assertFalse(bool(torch.isnan(out_sk).any().item()))
        self.assertLess(float((out_sk.float() - ref).abs().max().item()), 3e-3)

    def test_native_tree_attention_bf16_and_fp8_eager_and_cuda_graph(self):
        from sglang.srt.beam_search.flashspec.native_attention import (
            NativeTreeAttention,
        )

        backend = NativeTreeAttention
        torch.manual_seed(11)
        device = "cuda"
        hq, hkv, d = 16, 8, 128
        n1, n2 = 64, 192
        M = n1 + n2
        scale = d**-0.5

        for kv_dtype, k_scale, v_scale, tol in [
            (torch.bfloat16, 1.0, 1.0, 3e-3),
            (torch.float8_e4m3fn, 0.35, 0.42, 4e-2),
        ]:
            with self.subTest(kv_dtype=kv_dtype):
                total_slots = 1024
                k_raw = (
                    torch.randn(
                        (total_slots, hkv, d), device=device, dtype=torch.bfloat16
                    )
                    * 0.4
                )
                v_raw = (
                    torch.randn(
                        (total_slots, hkv, d), device=device, dtype=torch.bfloat16
                    )
                    * 0.4
                )
                k_buf = k_raw.to(kv_dtype)
                v_buf = v_raw.to(kv_dtype)
                q = torch.randn((M, hq, d), device=device, dtype=torch.bfloat16) * 0.3

                layer = SimpleNamespace(
                    layer_id=0,
                    tp_q_head_num=hq,
                    head_dim=d,
                    scaling=scale,
                    logit_cap=0.0,
                    k_scale_float=k_scale,
                    v_scale_float=v_scale,
                )
                kv_layers = SimpleNamespace(
                    read=lambda lid, kv=(k_buf, v_buf): SimpleNamespace(kv=lambda: kv)
                )

                for use_cg in (False, True):
                    cascade = backend(
                        num_qo_heads=hq,
                        num_kv_heads=hkv,
                        head_dim=d,
                        q_dtype=torch.bfloat16,
                        kv_dtype=kv_dtype,
                        device=device,
                        max_rows=M,
                        max_prompt_len=1024,
                        use_cuda_graph=use_cg,
                    )

                    # Test two distinct prompt lengths (verifies dynamic P replay under CUDA Graph!).
                    graph = None
                    q_static = q.clone()
                    out_static = None
                    for P in (128, 308):
                        prompt_slots = torch.arange(P, dtype=torch.int32, device=device)
                        d1_slots = torch.arange(
                            P, P + n1, dtype=torch.int32, device=device
                        )
                        d2_slots = torch.arange(
                            P + n1, P + M, dtype=torch.int32, device=device
                        )
                        d2_par = d1_slots[torch.arange(n2, device=device) % n1]
                        indptr, indices = build_tree_suffix_layout(
                            d1_slots=d1_slots,
                            d2_slots=d2_slots,
                            d2_parent_slots=d2_par,
                        )
                        meta = cascade.plan_tree(
                            prompt_slots=prompt_slots,
                            suffix_kv_indptr=indptr,
                            suffix_kv_indices=indices,
                            num_rows=M,
                        )
                        fb = SimpleNamespace(
                            beam=SimpleNamespace(tree_attention_metadata=meta)
                        )
                        if not use_cg:
                            out = backend.forward(
                                q.view(M, hq * d), layer, fb, kv_layers
                            ).view(M, hq, d)
                        else:
                            if graph is None:
                                # Warmup + capture on first P
                                _ = backend.forward(
                                    q_static.view(M, hq * d), layer, fb, kv_layers
                                )
                                torch.cuda.synchronize()
                                graph = torch.cuda.CUDAGraph()
                                with torch.cuda.graph(graph):
                                    out_static = backend.forward(
                                        q_static.view(M, hq * d), layer, fb, kv_layers
                                    )
                                torch.cuda.synchronize()
                            q_static.copy_(q)
                            graph.replay()
                            out = out_static.view(M, hq, d).clone()

                        suffix_rows = [[int(d1_slots[i])] for i in range(n1)] + [
                            [int(d2_par[j]), int(d2_slots[j])] for j in range(n2)
                        ]
                        ref = self._reference_tree_sdpa(
                            q,
                            k_buf,
                            v_buf,
                            prompt_slots.long(),
                            suffix_rows,
                            scale,
                            k_scale,
                            v_scale,
                        )
                        diff = float((out.float() - ref).abs().max().item())
                        self.assertFalse(bool(torch.isnan(out).any().item()))
                        self.assertLess(
                            diff,
                            tol,
                            f"kv_dtype={kv_dtype} use_cg={use_cg} P={P} max_diff={diff}",
                        )

    def test_eagle_attn_drafter_loads_real_checkpoints_bf16_and_fp8(self):
        """If trained checkpoints are mounted, verify 0-missing-key load & BF16/FP8 execution."""
        ckpts = [
            ("/flashspec_prev/checkpoints/sohu-v2_eagle_attn.pt", False),
            ("/flashspec_prev/checkpoints/onerec_eagle_attn_2l.pt", True),
        ]
        found = [(p, is_2l) for p, is_2l in ckpts if os.path.exists(p)]
        if not found:
            self.skipTest("Trained EagleSidAttn checkpoints not mounted in test env")

        trie = _make_synthetic_trie(codebook_size=64, token_start=151669, device="cuda")
        valid_roots = torch.nonzero(trie.root_mask, as_tuple=False).squeeze(-1)[:16]
        root_scores = torch.linspace(-0.2, -2.5, len(valid_roots), device="cuda")
        h_last = torch.randn(2048, device="cuda", dtype=torch.bfloat16)
        root_emb = torch.randn((64, 2048), device="cuda", dtype=torch.bfloat16)
        lm_w1 = torch.randn((64, 2048), device="cuda", dtype=torch.bfloat16)

        for ckpt_path, expected_2l in found:
            drafter = EagleSidAttnDrafter(
                trie,
                ckpt_path=ckpt_path,
                hidden_size=2048,
                num_q_heads=16,
                num_kv_heads=8,
                head_dim=128,
                device="cuda",
                dtype=torch.bfloat16,
            )
            self.assertEqual(drafter.is_2l, expected_2l)
            for kv_dt in (torch.bfloat16, torch.float8_e4m3fn):
                pkv = {
                    lid: (
                        torch.randn(
                            (128, 8, 128), device="cuda", dtype=torch.bfloat16
                        ).to(kv_dt),
                        torch.randn(
                            (128, 8, 128), device="cuda", dtype=torch.bfloat16
                        ).to(kv_dt),
                    )
                    for lid in drafter.kv_layers
                }
                prop = drafter.propose_d2(
                    d1_a_codes=valid_roots,
                    d1_root_scores=root_scores,
                    n2_budget=32,
                    h_last=h_last,
                    prompt_kv_by_layer=pkv,
                    root_embed_table=root_emb,
                    lm_head_d1_weight=lm_w1,
                )
                self.assertEqual(prop.a_codes.numel(), 32)
                self.assertTrue(
                    bool(trie.level1_masks[prop.a_codes, prop.b_codes].all().item())
                )


if __name__ == "__main__":
    unittest.main()
