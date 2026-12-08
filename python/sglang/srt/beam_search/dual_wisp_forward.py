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
"""Run Dual-WiSP over a synchronous single-request SGLang decode batch."""

import logging
from collections import Counter
from dataclasses import replace
from functools import lru_cache

import torch
from sglang.srt.beam_search.dual_wisp import DualWiSPCandidates, dual_wisp_candidates
from sglang.srt.beam_search.forward_inputs import BeamForwardInputs
from sglang.srt.beam_search.joint_select import (
    FinalSelect,
    select_final_topk,
    select_no_stop,
)
from sglang.srt.beam_search.logits_capture import BeamLogitsCapture
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.runtime_context import get_exec, get_parallel, get_schedule

logger = logging.getLogger(__name__)
_stats = Counter()


@lru_cache
def _stable_final_topk(device: torch.device, width: int, candidate_width: int) -> bool:
    # On these shapes this build's CUDA TopK gathers above-cutoff entries in
    # flat index order and sorts them with CUB's stable block radix sort.
    return (
        (width, candidate_width)
        in {(500, 500), (1000, 512), (1000, 1000), (2000, 512), (2000, 2000)}
        and torch.version.git_version == "5c4886908584029761b579af026dcfb627c84070"
        and torch.cuda.get_device_capability(device) == (12, 0)
        and torch.cuda.get_device_name(device) == "NVIDIA GeForce RTX 5090"
    )


def try_dual_wisp(batch, original, runner):
    tail = batch.beam_tail
    if tail is None or tail.num_base_rows != 1:
        return None
    group = tail.entries[0].group
    trie = group.dual_wisp_constraint
    width = group.beam_width
    if (
        trie is None
        or width < 4
        or group.num_generated != 1
        or original.batch_size != width
        or not batch.forward_mode.is_decode()
        or not get_schedule().disable_overlap_schedule
        or get_parallel().tp_size != 1
        or get_parallel().pp_size != 1
        # Changing the forward row count can change BF16 beam scores when
        # the model is running with ordinary, shape-dependent kernels.
        or not get_exec().deterministic.enable_deterministic_inference
        or get_exec().overlap.enable_two_batch_overlap
        or original.input_ids_from_graph
        or original.input_ids is None
        or not original.input_ids.is_cuda
        or original.beam is None
        or original.beam.attention_metadata is not None
        or runner.forward_observer is not None
    ):
        return None
    # The scheduled root slots stay in place. A temporary suffix uses the
    # same request rows and a disjoint KV window, reused after scoring leaves.
    allocator = runner.token_to_kv_pool_allocator
    if allocator.page_size != 1:
        return None
    scratch = allocator.alloc(width)
    if scratch is None:
        return None
    prompt = group.prompt_len
    rows = original.req_pool_indices
    root_slots = batch.out_cache_loc
    mapping = runner.req_to_token_pool.req_to_token
    saved_mapping = mapping[rows, prompt : prompt + 2].clone()
    candidate_width = min(width, trie.config.codebook_size)
    graph_runs = rows_scored = model_rows = forwards = 0
    device = original.input_ids.device
    base_input_ids = original.input_ids
    # Sparse terminal catalogs need more prefixes to fill a complete beam.
    # Run both native-width rounds in one scheduler step without speculating.
    _, middle_cardinality, terminal_cardinality = trie.level_cardinalities
    use_unpruned_decode = (
        group.num_return == width and terminal_cardinality <= 2 * middle_cardinality
    )
    # Long prompts make a large terminal repair expensive. Use a larger
    # graph bucket to score more prefixes early for a wide Top-K.
    draft_width = 192 if prompt >= 1024 and group.num_return >= 32 else 96

    def forward_logits(forward):
        nonlocal graph_runs, rows_scored, model_rows, forwards
        result = runner.forward(forward)
        count = forward.batch_size
        forwards += 1
        rows_scored += count
        graph_runs += result.can_run_graph
        model_rows += (
            runner.decode_cuda_graph_runner.bs if result.can_run_graph else count
        )
        return result.logits_output

    def run_forward(input_ids, req_rows, slots, num_roots):
        count = req_rows.numel()
        num_leaves = count - num_roots
        if num_leaves == 0 or num_roots == 0:
            delta_cpu = delta = int(num_leaves > 0)
        else:
            delta_cpu = torch.zeros(
                count, dtype=original.seq_lens_cpu.dtype, pin_memory=True
            )
            delta_cpu[num_roots:] = 1
            delta = delta_cpu.to(device, non_blocking=True)
        trie_levels = None
        if original.beam.trie_levels is not None:
            trie_levels = original.beam.trie_levels[:count].new_full((count,), 1)
            trie_levels[num_roots:] = 2
        forward = replace(
            original,
            batch_size=count,
            input_ids=input_ids.contiguous(),
            req_pool_indices=req_rows,
            seq_lens=original.seq_lens[:count]
            + (
                delta.to(original.seq_lens.dtype)
                if isinstance(delta, torch.Tensor)
                else delta
            ),
            seq_lens_cpu=original.seq_lens_cpu[:count] + delta_cpu,
            orig_seq_lens=original.orig_seq_lens[:count]
            + (
                delta.to(original.orig_seq_lens.dtype)
                if isinstance(delta, torch.Tensor)
                else delta
            ),
            seq_lens_sum=(prompt + 1) * count + num_leaves,
            max_seq_len_host=prompt + 1 + int(num_leaves > 0),
            positions=original.positions[:count] + delta,
            out_cache_loc=slots,
            attention_kv_len_lower_bound=prompt + 1 + int(num_roots == 0),
            beam=BeamForwardInputs(trie_levels=trie_levels),
        )
        runner.runner_ids.own_plan(forward).bind(forward, runner.runner_ids)
        forward._init_num_token_non_padded(device=runner.device, is_draft_worker=False)
        return forward_logits(forward)

    def score_rows(output, slice_, depth, prefixes):
        start = trie.prefix_token_starts[:depth]
        logits = output.next_token_logits[slice_]
        normalizers = (
            [output.beam_normalizer[slice_]]
            if output.beam_normalizer is not None
            else None
        )
        pieces = [logits]
        if use_unpruned_decode and normalizers is None:
            # Match the native leader/tail normalization for dense logits.
            pieces = [logits[:1], logits[1:]]
        values, tokens = trie.topk_logprobs(
            pieces,
            prefixes - start,
            depth,
            width,
            normalizers,
        )
        return tokens, values

    def score(depth, prefixes, parents):
        count = parents.numel()
        if depth == 1:
            output = run_forward(
                prefixes[:, -1], rows[parents], root_slots[parents], count
            )
            return score_rows(output, slice(None), depth, prefixes)
        req_rows = rows[:count]
        slots = scratch[:count]
        try:
            mapping[req_rows, prompt] = root_slots[parents].to(mapping.dtype)
            mapping[req_rows, prompt + 1] = slots.to(mapping.dtype)
            output = run_forward(prefixes[:, -1], req_rows, slots, 0)
            return score_rows(output, slice(None), depth, prefixes)
        finally:
            mapping[req_rows, prompt : prompt + 2] = saved_mapping[:count]

    def score_mixed(repair, spine, spine_roots, initial):
        # The spine reads already-populated root KV. Its temporary request
        # rows come from the initial wave, disjoint from the root repair rows.
        root_count, leaf_count = repair.numel(), spine_roots.numel()
        leaf_row_indices = initial[:leaf_count]
        leaf_rows = rows[leaf_row_indices]
        leaf_slots = scratch[:leaf_count]
        repaired_roots = base_input_ids[repair]
        try:
            mapping[leaf_rows, prompt] = root_slots[spine_roots].to(mapping.dtype)
            mapping[leaf_rows, prompt + 1] = leaf_slots.to(mapping.dtype)
            output = run_forward(
                torch.cat((repaired_roots, spine[:, -1])),
                torch.cat((rows[repair], leaf_rows)),
                torch.cat((root_slots[repair], leaf_slots)),
                root_count,
            )
            return (
                score_rows(output, slice(0, root_count), 1, repaired_roots[:, None]),
                score_rows(output, slice(root_count, None), 2, spine),
            )
        finally:
            mapping[leaf_rows, prompt : prompt + 2] = saved_mapping[leaf_row_indices]

    try:
        roots = base_input_ids.long()
        if use_unpruned_decode:
            middle_tokens, middle_scores = score_rows(
                forward_logits(original), slice(None), 1, roots[:, None]
            )
            middle = select_final_topk(
                group.frontier_cum_logprobs, middle_scores, middle_tokens, width
            )
            prefixes = torch.stack((roots[middle.parent_idx], middle.tokens), dim=1)
            final_tokens, final_scores = score(2, prefixes, middle.parent_idx)
            candidates = DualWiSPCandidates(
                middle.parent_idx,
                middle.cum_logprobs,
                prefixes,
                final_tokens,
                final_scores,
                width,
            )
        else:
            candidates = dual_wisp_candidates(
                roots,
                group.frontier_cum_logprobs,
                width,
                candidate_width,
                group.num_return,
                score,
                score_mixed,
                stable_final_topk=_stable_final_topk(device, width, candidate_width),
                draft_width=draft_width,
            )
    finally:
        allocator.free(scratch)

    _stats.update(
        attempts=1,
        accepted=int(candidates is not None),
        full_width_unpruned=int(use_unpruned_decode),
        rows=rows_scored,
        model_rows=model_rows,
        forwards=forwards,
        graph_replays=graph_runs,
    )
    if _stats["attempts"] == 1 or _stats["attempts"] % 32 == 0:
        logger.info("Dual-WiSP %s", dict(_stats))
    if candidates is None:
        return None

    first = select_no_stop(
        candidates.middle_scores,
        candidates.middle_parents,
        candidates.prefixes[:, 1],
        width,
    )
    final = candidates.final_selection
    if final is None:
        final = select_final_topk(
            first.new_cum_logprobs,
            candidates.final_scores,
            candidates.final_tokens,
            candidates.final_select_width,
        )
    if candidates.final_select_width > group.num_return:
        k = group.num_return
        final = FinalSelect(
            tokens=final.tokens[:k],
            parent_idx=final.parent_idx[:k],
            cum_logprobs=final.cum_logprobs[:k],
        )
    placeholder = candidates.final_scores[:1, :1]
    return GenerationBatchResult(
        logits_output=LogitsProcessorOutput(
            next_token_logits=placeholder,
            beam=BeamLogitsCapture(leader_logits=placeholder, dual_wisp=(first, final)),
        ),
        next_token_ids=torch.zeros(1, dtype=torch.int64),
        can_run_cuda_graph=forwards == graph_runs,
        iteration_ids=original.iteration_ids,
    )
