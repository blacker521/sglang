"""Unit tests for TriSpec-BB exact dual-certificate branch-and-bound beam search."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from safetensors.torch import save_file

from sglang.srt.beam_search.beam_group import BeamGroup, BeamGroupState
from sglang.srt.beam_search.fork import free_member_rows
from sglang.srt.beam_search.joint_select import (
    joint_select,
    select_final_topk,
    trie_extension_ranks,
)
from sglang.srt.beam_search.trie_config import TrieOutputHeadConfig
from sglang.srt.beam_search.trie_constraint import BeamTrieConstraint
from sglang.srt.beam_search.trispec import TriSpecConfig, TriSpecEngine
from sglang.srt.managers.req import ReqKvInfo
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


def _build_synthetic_trie(
    tmp_dir: str,
    *,
    codebook_size: int = 32,
    token_start: int = 100,
    seed: int = 7,
) -> tuple[Path, dict[int, dict[int, list[int]]]]:
    rng = np.random.default_rng(seed)
    tree: dict[int, dict[int, list[int]]] = {}
    root_ids = sorted(rng.choice(codebook_size, size=18, replace=False).tolist())
    for a in root_ids:
        b_cnt = int(rng.integers(2, 8))
        bs = sorted(rng.choice(codebook_size, size=b_cnt, replace=False).tolist())
        tree[a] = {}
        for b in bs:
            c_cnt = int(rng.integers(1, 6))
            cs = sorted(rng.choice(codebook_size, size=c_cnt, replace=False).tolist())
            tree[a][b] = cs

    return _write_trie(tmp_dir, tree, token_start, codebook_size), tree


def _write_trie(tmp_dir, tree, token_start, codebook_size):
    root_ids = sorted(tree)
    l1_offsets, l1_ids = [0], []
    l2_offsets, l2_ids = [0], []
    for a in root_ids:
        for b in sorted(tree[a]):
            l1_ids.append(b)
            l2_ids.extend(tree[a][b])
            l2_offsets.append(len(l2_ids))
        l1_offsets.append(len(l1_ids))

    path = Path(tmp_dir) / "trie_output_head.safetensors"
    save_file(
        {
            "root_token_ids": torch.tensor(root_ids, dtype=torch.int32),
            "level1_offsets": torch.tensor(l1_offsets, dtype=torch.int32),
            "level1_token_ids": torch.tensor(l1_ids, dtype=torch.int32),
            "level2_offsets": torch.tensor(l2_offsets, dtype=torch.int32),
            "level2_token_ids": torch.tensor(l2_ids, dtype=torch.int32),
        },
        str(path),
        metadata={
            "format_version": "1",
            "token_start": str(token_start),
            "codebook_size": str(codebook_size),
            "num_codebooks": "3",
        },
    )
    return path


def _brute_force_beam_oracle(
    tree: dict[int, dict[int, list[int]]],
    logits_d0: torch.Tensor,
    logits_d1: dict[int, torch.Tensor],
    logits_d2: dict[tuple[int, int], torch.Tensor],
    *,
    token_start: int,
    codebook_size: int,
    beam_width: int,
    num_return: int,
    legal_renorm: bool = False,
) -> list[tuple[list[int], float]]:
    def _score_subset(logits: torch.Tensor, abs_tokens: list[int]) -> dict[int, float]:
        if legal_renorm:
            sub = logits[abs_tokens].float()
            lp = sub - torch.logsumexp(sub, dim=-1)
            return {t: float(v.item()) for t, v in zip(abs_tokens, lp)}
        lp_full = torch.log_softmax(logits.float(), dim=-1)
        return {t: float(lp_full[t].item()) for t in abs_tokens}

    root_toks = [token_start + a for a in tree]
    lp0_map = _score_subset(logits_d0, root_toks)
    roots = sorted(
        ((lp0_map[token_start + a], a) for a in tree),
        reverse=True,
    )[:beam_width]

    pairs = []
    for s0, a in roots:
        b_toks = [token_start + codebook_size + b for b in tree[a]]
        lp1_map = _score_subset(logits_d1[a], b_toks)
        for b in tree[a]:
            pairs.append((s0 + lp1_map[token_start + codebook_size + b], a, b))
    pairs.sort(key=lambda x: x[0], reverse=True)
    pairs = pairs[:beam_width]

    leaves = []
    for s1, a, b in pairs:
        c_toks = [token_start + 2 * codebook_size + c for c in tree[a][b]]
        lp2_map = _score_subset(logits_d2[(a, b)], c_toks)
        for c in tree[a][b]:
            s2 = s1 + lp2_map[token_start + 2 * codebook_size + c]
            toks = [
                token_start + a,
                token_start + codebook_size + b,
                token_start + 2 * codebook_size + c,
            ]
            leaves.append((toks, s2))
    leaves.sort(key=lambda x: x[1], reverse=True)
    return leaves[:num_return]


class _FakeKvStorage:
    def __init__(self, max_rows: int = 64):
        self._free_rows = list(range(1, max_rows))
        self.next_slot = 100
        self.allocated_slots: set[int] = set()
        self.freed_slots: set[int] = set()

    def take_rows(self, n: int):
        if len(self._free_rows) < n:
            return None
        out = self._free_rows[:n]
        del self._free_rows[:n]
        return out

    def release_rows(self, rows):
        self._free_rows.extend(rows)

    def alloc_slots(self, n: int) -> torch.Tensor:
        slots = list(range(self.next_slot, self.next_slot + n))
        self.next_slot += n
        self.allocated_slots.update(slots)
        return torch.tensor(slots, dtype=torch.int32)

    def free_tokens(self, slots: torch.Tensor):
        for s in slots.tolist():
            assert s in self.allocated_slots and s not in self.freed_slots, (
                f"Double-free or invalid free of slot {s}"
            )
            self.freed_slots.add(s)


class TestTriSpecBeamExactness(CustomTestCase):
    def test_exact_parity_across_wave_caps_and_zero_kv_leak(self):
        token_start = 100
        codebook_size = 32
        vocab_size = token_start + 3 * codebook_size + 16
        prompt_len = 8

        with tempfile.TemporaryDirectory() as tmp:
            trie_path, tree = _build_synthetic_trie(
                tmp, codebook_size=codebook_size, token_start=token_start
            )
            trie_cfg = TrieOutputHeadConfig(
                tensor_path=str(trie_path),
                token_start=token_start,
                codebook_size=codebook_size,
                num_codebooks=3,
            )
            constraint = BeamTrieConstraint.load(trie_cfg, device="cpu")

            gen = torch.Generator().manual_seed(1234)
            logits_d0 = torch.randn(vocab_size, generator=gen)
            logits_d1 = {a: torch.randn(vocab_size, generator=gen) for a in tree}
            logits_d2 = {
                (a, b): torch.randn(vocab_size, generator=gen)
                for a, bs in tree.items()
                for b in bs
            }

            beam_width = 16
            num_return = 5
            expected = _brute_force_beam_oracle(
                tree,
                logits_d0,
                logits_d1,
                logits_d2,
                token_start=token_start,
                codebook_size=codebook_size,
                beam_width=beam_width,
                num_return=num_return,
            )

            # Test multiple aggressive wave caps (including tight chunking = 3, 5, 16)
            for wave_cap in (3, 5, 16):
                cfg = TriSpecConfig(
                    enabled=True,
                    online_bayes=True,
                    min_beam_width=4,
                    initial_width=min(3, wave_cap),
                    d2_chunk_width=min(3, wave_cap),
                    max_wave_width=wave_cap,
                )
                engine = TriSpecEngine(constraint, cfg, torch.device("cpu"))
                storage = _FakeKvStorage(max_rows=64)
                req_to_token = torch.zeros((64, 32), dtype=torch.int32)
                req_to_token[0, :prompt_len] = torch.arange(prompt_len, dtype=torch.int32)

                kv_info = ReqKvInfo()
                kv_info.req_pool_idx = 0
                kv_info.set_row_len(prompt_len)
                class _DummyLeader:
                    def __init__(self, kv, origin_input_ids):
                        self.kv = kv
                        self.origin_input_ids = origin_input_ids
                        self.output_ids = []

                leader = _DummyLeader(
                    kv=kv_info,
                    origin_input_ids=[1, 2, 3, token_start + next(iter(tree)), 5, 6, 7, 8],
                )

                group = BeamGroup(
                    beam_width=beam_width,
                    max_new_tokens=3,
                    num_return=num_return,
                    device="cpu",
                    device_history=True,
                )
                group.leader = leader
                group.prompt_len = prompt_len
                group.trispec = engine.create_group_state(
                    beam_width=beam_width,
                    num_return=num_return,
                    prompt_len=prompt_len,
                    max_pool_rows=64,
                )

                stashed_tokens: dict[int, int] = {}

                def resize_rows(g: BeamGroup, total_width: int):
                    need_m = total_width - 1
                    cur_m = g.num_member_rows
                    if cur_m < need_m:
                        new_r = storage.take_rows(need_m - cur_m)
                        new_t = torch.tensor(new_r, dtype=torch.int64)
                        req_to_token[new_t, :prompt_len] = req_to_token[0, :prompt_len]
                        if g.member_rows is None:
                            g.member_rows = new_t
                            g.member_rows_cpu = new_t.clone()
                            g.all_rows = torch.cat(
                                [torch.tensor([0], dtype=torch.int64), g.member_rows]
                            )
                        else:
                            g.member_rows = torch.cat([g.member_rows, new_t])
                            g.member_rows_cpu = torch.cat([g.member_rows_cpu, new_t.clone()])
                            g.all_rows = torch.cat([g.all_rows, new_t])
                    elif cur_m > need_m:
                        storage.release_rows(g.member_rows_cpu[need_m:].tolist())
                        g.member_rows = g.member_rows[:need_m].contiguous()
                        g.member_rows_cpu = g.member_rows_cpu[:need_m].contiguous()
                        g.all_rows = g.all_rows[:total_width].contiguous()

                def stash_tokens(rows: torch.Tensor, toks: torch.Tensor):
                    for r, t in zip(rows.tolist(), toks.tolist()):
                        stashed_tokens[r] = t

                # Step 0: Prefill
                engine.stage_prefill(group, logits_d0.unsqueeze(0), None, tick=0)
                done = engine.commit_prefill(
                    group, resize_rows_fn=resize_rows, stash_tokens_fn=stash_tokens
                )
                self.assertFalse(done)

                # Decode waves until Theorem 1 exact convergence
                slot_to_c0: dict[int, int] = {}
                tick = 1
                while not done:
                    st = group.trispec
                    depth = st.active_depth
                    all_rows = group.all_rows
                    slots = storage.alloc_slots(int(all_rows.numel()))
                    write_pos = st.target_pre_decode_seq_len
                    req_to_token[all_rows, write_pos] = slots
                    leader.kv.set_row_len(write_pos + 1)

                    row_logits = []
                    for row_id, slot_id in zip(all_rows.tolist(), slots.tolist()):
                        tok = stashed_tokens[row_id]
                        if depth == 1:
                            c0 = tok - token_start
                            slot_to_c0[slot_id] = c0
                            row_logits.append(logits_d1[c0])
                        else:
                            par_slot = int(req_to_token[row_id, prompt_len].item())
                            c0 = slot_to_c0[par_slot]
                            c1 = tok - (token_start + codebook_size)
                            row_logits.append(logits_d2[(c0, c1)])
                    stacked = torch.stack(row_logits, dim=0)
                    pieces = [stacked[:1], stacked[1:]]

                    engine.stage_decode_wave(group, pieces, None, req_to_token, tick=tick)
                    # Check exact KV slot accounting mid-flight.
                    held_total = (
                        leader.kv.kv_allocated_len - prompt_len
                    ) + group.extra_uncached_tokens()
                    self.assertEqual(
                        held_total, len(storage.allocated_slots - storage.freed_slots)
                    )

                    done = engine.commit_decode(
                        group,
                        req_to_token=req_to_token,
                        storage=storage,
                        resize_rows_fn=resize_rows,
                        stash_tokens_fn=stash_tokens,
                    )
                    tick += 1
                    self.assertLess(tick, 30, "TriSpec failed to terminate")

                group.state = BeamGroupState.FINISHED
                actual = group.finalize()
                free_member_rows(group, storage)

                # Verify 100% zero KV leak and zero req-row leak.
                self.assertEqual(storage.allocated_slots, storage.freed_slots)
                self.assertEqual(leader.kv.kv_allocated_len, prompt_len)
                self.assertIsNone(group.member_rows)

                # Verify 100% bit-exact match with brute-force width-B oracle.
                self.assertEqual(len(actual), len(expected))
                for got, (exp_toks, exp_cum) in zip(actual, expected):
                    self.assertEqual(got.tokens, exp_toks)
                    self.assertAlmostEqual(got.cum_logprob, exp_cum, places=5)

    def test_mode_b_legal_renorm_n_equals_b_exact_parity(self):
        """Legal-set decoding must match the brute-force oracle
        even when num_return == beam_width (n == B), while skipping unary D2 nodes."""
        token_start = 100
        codebook_size = 32
        vocab_size = token_start + 3 * codebook_size + 16
        prompt_len = 8

        with tempfile.TemporaryDirectory() as tmp:
            trie_path, tree = _build_synthetic_trie(
                tmp, codebook_size=codebook_size, token_start=token_start, seed=19
            )
            trie_cfg = TrieOutputHeadConfig(
                tensor_path=str(trie_path),
                token_start=token_start,
                codebook_size=codebook_size,
                num_codebooks=3,
            )
            constraint = BeamTrieConstraint.load(trie_cfg, device="cpu")

            gen = torch.Generator().manual_seed(5678)
            logits_d0 = torch.randn(vocab_size, generator=gen)
            logits_d1 = {a: torch.randn(vocab_size, generator=gen) for a in tree}
            logits_d2 = {
                (a, b): torch.randn(vocab_size, generator=gen)
                for a, bs in tree.items()
                for b in bs
            }

            beam_width = 16
            num_return = 16  # n == B!
            expected = _brute_force_beam_oracle(
                tree,
                logits_d0,
                logits_d1,
                logits_d2,
                token_start=token_start,
                codebook_size=codebook_size,
                beam_width=beam_width,
                num_return=num_return,
                legal_renorm=True,
            )

            # Test both chunked wave caps and the default overlapped 2-wave fast path
            # (initial_width=None, wave_cap=16 -> wide_static_wave1=True).
            cases = [
                (4, 4, False),
                (8, 4, False),
                (16, 4, False),
                (16, None, True),
            ]
            for wave_cap, init_w, expect_static_w1 in cases:
                cfg = TriSpecConfig(
                    enabled=True,
                    online_bayes=True,
                    legal_renorm=True,
                    min_beam_width=2,
                    initial_width=init_w,
                    max_wave_width=wave_cap,
                )
                engine = TriSpecEngine(constraint, cfg, torch.device("cpu"))
                self.assertTrue(engine.should_enable_for_request(beam_width, num_return))

                storage = _FakeKvStorage(max_rows=64)
                req_to_token = torch.zeros((64, 32), dtype=torch.int32)
                req_to_token[0, :prompt_len] = torch.arange(prompt_len, dtype=torch.int32)
                kv_info = ReqKvInfo()
                kv_info.req_pool_idx = 0
                kv_info.set_row_len(prompt_len)

                class _DummyLeader:
                    def __init__(self, kv, origin_input_ids):
                        self.kv = kv
                        self.origin_input_ids = origin_input_ids
                        self.output_ids = []

                leader = _DummyLeader(kv_info, [1, 2, 3, 4, 5, 6, 7, 8])
                group = BeamGroup(
                    beam_width=beam_width,
                    max_new_tokens=3,
                    num_return=num_return,
                    device="cpu",
                    device_history=True,
                )
                group.leader = leader
                group.prompt_len = prompt_len
                group.trispec = engine.create_group_state(
                    beam_width=beam_width,
                    num_return=num_return,
                    prompt_len=prompt_len,
                    max_pool_rows=64,
                )
                self.assertEqual(group.trispec.wide_static_wave1, expect_static_w1)
                stashed_tokens: dict[int, int] = {}

                def resize_rows(g: BeamGroup, total_width: int):
                    need_m = total_width - 1
                    cur_m = g.num_member_rows
                    if cur_m < need_m:
                        new_r = storage.take_rows(need_m - cur_m)
                        new_t = torch.tensor(new_r, dtype=torch.int64)
                        req_to_token[new_t, :prompt_len] = req_to_token[0, :prompt_len]
                        if g.member_rows is None:
                            g.member_rows = new_t
                            g.member_rows_cpu = new_t.clone()
                            g.all_rows = torch.cat(
                                [torch.tensor([0], dtype=torch.int64), g.member_rows]
                            )
                        else:
                            g.member_rows = torch.cat([g.member_rows, new_t])
                            g.member_rows_cpu = torch.cat([g.member_rows_cpu, new_t.clone()])
                            g.all_rows = torch.cat([g.all_rows, new_t])
                    elif cur_m > need_m:
                        storage.release_rows(g.member_rows_cpu[need_m:].tolist())
                        g.member_rows = g.member_rows[:need_m].contiguous()
                        g.member_rows_cpu = g.member_rows_cpu[:need_m].contiguous()
                        g.all_rows = g.all_rows[:total_width].contiguous()

                def stash_tokens(rows: torch.Tensor, toks: torch.Tensor):
                    for r, t in zip(rows.tolist(), toks.tolist()):
                        stashed_tokens[r] = t

                engine.stage_prefill(
                    group,
                    logits_d0.unsqueeze(0),
                    None,
                    tick=0,
                    resize_rows_fn=resize_rows,
                    stash_tokens_fn=stash_tokens,
                )
                if expect_static_w1:
                    self.assertIsNotNone(group.all_rows)
                    self.assertEqual(int(group.all_rows.numel()), beam_width)
                done = engine.commit_prefill(
                    group, resize_rows_fn=resize_rows, stash_tokens_fn=stash_tokens
                )
                self.assertFalse(done)

                slot_to_c0: dict[int, int] = {}
                tick = 1
                while not done:
                    st = group.trispec
                    depth = st.active_depth
                    all_rows = group.all_rows
                    slots = storage.alloc_slots(int(all_rows.numel()))
                    write_pos = st.target_pre_decode_seq_len
                    req_to_token[all_rows, write_pos] = slots
                    leader.kv.set_row_len(write_pos + 1)

                    row_logits = []
                    for row_id, slot_id in zip(all_rows.tolist(), slots.tolist()):
                        tok = stashed_tokens[row_id]
                        if depth == 1:
                            c0 = tok - token_start
                            slot_to_c0[slot_id] = c0
                            # Simulate compact codebook-1 logits with normalizer=None!
                            s1_base = token_start + codebook_size
                            row_logits.append(logits_d1[c0][s1_base : s1_base + codebook_size])
                        else:
                            par_slot = int(req_to_token[row_id, prompt_len].item())
                            c0 = slot_to_c0[par_slot]
                            c1 = tok - (token_start + codebook_size)
                            s2_base = token_start + 2 * codebook_size
                            row_logits.append(logits_d2[(c0, c1)][s2_base : s2_base + codebook_size])
                    stacked = torch.stack(row_logits, dim=0)
                    pieces = [stacked[:1], stacked[1:]]

                    engine.stage_decode_wave(group, pieces, None, req_to_token, tick=tick)
                    if expect_static_w1 and depth == 2:
                        self.assertTrue(group.launch_complete())
                    done = engine.commit_decode(
                        group,
                        req_to_token=req_to_token,
                        storage=storage,
                        resize_rows_fn=resize_rows,
                        stash_tokens_fn=stash_tokens,
                    )
                    tick += 1
                    self.assertLess(tick, 30)

                if expect_static_w1:
                    self.assertLessEqual(group.trispec.decode_waves, 2)
                group.state = BeamGroupState.FINISHED
                actual = group.finalize()
                free_member_rows(group, storage)

                self.assertEqual(storage.allocated_slots, storage.freed_slots)
                self.assertEqual(leader.kv.kv_allocated_len, prompt_len)
                self.assertEqual(len(actual), len(expected))
                for got, (exp_toks, exp_cum) in zip(actual, expected):
                    self.assertEqual(got.tokens, exp_toks)
                    self.assertAlmostEqual(got.cum_logprob, exp_cum, places=5)


    def _run_frozen_waves(self, tree, logits, beam_width, num_return, config):
        """Run real selection and wave transitions with frozen model logits."""
        token_start, size = 1, 4
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_trie(tmp, tree, token_start, size)
            constraint = BeamTrieConstraint.load(
                TrieOutputHeadConfig(str(path), token_start, size, 3), device="cpu"
            )
            engine = TriSpecEngine(constraint, config, torch.device("cpu"))
            group = BeamGroup(
                beam_width=beam_width, max_new_tokens=3, num_return=num_return
            )
            state = engine.create_group_state(
                beam_width=beam_width, num_return=num_return, prompt_len=1, max_pool_rows=8
            )
            group.trispec = state
            storage = _FakeKvStorage()
            mapping = torch.zeros((8, 4), dtype=torch.int32)
            waves = []

            def resize_rows(group, width):
                group.all_rows = torch.arange(width)

            def stash_tokens(rows, tokens):
                pass

            engine.stage_prefill(
                group, logits[()].unsqueeze(0), None, 0,
                resize_rows_fn=resize_rows, stash_tokens_fn=stash_tokens,
            )
            done = engine.commit_prefill(
                group, resize_rows_fn=resize_rows, stash_tokens_fn=stash_tokens
            )
            for tick in range(1, 16):
                if done:
                    break
                prefix = [tuple(row) for row in state.wave_prefix_codes.tolist()]
                waves.append(prefix[:state.wave_real_count])
                prefixes = torch.stack([logits[row] for row in prefix])
                mapping[group.all_rows, state.target_pre_decode_seq_len] = (
                    storage.alloc_slots(state.wave_width)
                )
                engine.stage_decode_wave(
                    group, [prefixes[:1], prefixes[1:]], None, mapping, tick
                )
                done = engine.commit_decode(
                    group, req_to_token=mapping, storage=storage,
                    resize_rows_fn=resize_rows, stash_tokens_fn=stash_tokens,
                )
            self.assertTrue(done, "TriSpec did not finish the frozen request")
            results = [(r.tokens, r.cum_logprob) for r in group.finalize()]

            if not config.legal_renorm:
                return results, waves, None

            # Legal-set beam search, including per-row and joint truncation.
            prefix = torch.empty((1, 0), dtype=torch.long)
            cumulative = torch.zeros(1)
            stop_tokens = torch.empty(0, dtype=torch.long)
            for depth in range(3):
                rows = torch.stack([logits[tuple(row)] for row in prefix.tolist()])
                values, tokens = constraint.topk_logprobs(
                    [rows], prefix, depth, beam_width, legal_renorm=True,
                    cumulative_logprobs=cumulative,
                )
                ranks = trie_extension_ranks(prefix, tokens, size)
                if depth == 2:
                    select = select_final_topk(
                        cumulative, values, tokens, beam_width, tie_ranks=ranks
                    )
                    prefix = constraint.advance_prefixes(
                        prefix, select.parent_idx, select.tokens, depth
                    )
                    stock = [
                        ([token_start + i * size + code for i, code in enumerate(row)], score)
                        for row, score in zip(prefix.tolist(), select.cum_logprobs.tolist())
                    ]
                    return results, waves, stock
                select = joint_select(
                    cumulative, values, tokens, stop_tokens, beam_width,
                    num_output_candidates=beam_width, tie_ranks=ranks,
                )
                prefix = constraint.advance_prefixes(
                    prefix, select.parent_idx, select.next_tokens, depth
                )
                cumulative = select.new_cum_logprobs

    def test_recovers_truncated_leaf_after_prefix_eviction(self):
        tree = {0: {0: [0], 1: [0]}, 1: {0: [0]}, 2: {0: [0]}}

        def normalized_row(depth, children):
            logits = torch.full((13,), -torch.inf)
            for code, logprob in children.items():
                logits[1 + 4 * depth + code] = logprob
            # Put the remaining probability mass on an illegal token.
            logits[0] = torch.log1p(-logits.exp().sum())
            return logits

        logits = {
            (): normalized_row(0, {0: -1.0, 1: -2.0, 2: -2.4}),
            (0,): normalized_row(1, {0: -2.0, 1: -1.9}),
            (1,): normalized_row(1, {0: -0.5}),
            (2,): normalized_row(1, {0: -0.4}),
            (0, 0): normalized_row(2, {0: -0.1}),
            (0, 1): normalized_row(2, {0: -1.1}),
            (1, 0): normalized_row(2, {0: -2.7}),
            (2, 0): normalized_row(2, {0: -2.2}),
        }
        results, waves, _ = self._run_frozen_waves(
            tree, logits, beam_width=3, num_return=1,
            config=TriSpecConfig(
                enabled=True, online_bayes=False, min_beam_width=2,
                initial_width=2, d2_chunk_width=3, max_wave_width=3,
            ),
        )
        self.assertEqual([len(wave[0]) for wave in waves[:3]], [1, 2, 1])
        self.assertIn((0, 1), waves[1])
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0][0], [1, 6, 9])
        self.assertAlmostEqual(results[0][1], -4.0, places=6)

    def test_mode_b_ties_across_unary_and_decoded_leaves(self):
        tree = {0: {0: [0, 1]}, 1: {0: [0], 1: [0]}}
        logits = {(): torch.zeros(13)}
        for a, pairs in tree.items():
            logits[(a,)] = torch.zeros(13)
            for b in pairs:
                logits[(a, b)] = torch.zeros(13)

        results, waves, stock = self._run_frozen_waves(
            tree, logits, beam_width=2, num_return=2,
            config=TriSpecConfig(
                enabled=True, online_bayes=False, legal_renorm=True,
                min_beam_width=2, max_wave_width=2,
            ),
        )
        self.assertEqual(waves[1], [(0, 0)])  # The unary prefix skipped its D2 wave.
        self.assertEqual([tokens for tokens, score in stock], [[1, 5, 9], [1, 5, 10]])
        self.assertEqual(results, stock)


if __name__ == "__main__":
    unittest.main()
