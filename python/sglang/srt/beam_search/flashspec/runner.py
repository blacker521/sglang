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
"""FlashSpecBeamRunner: live SGLang execution engine for Tree-BSA beam speculation.

Invoked inside BeamCoordinator.select_leader_prefill() right after prompt prefill
finishes for an eligible trie-conditioned GenRec beam request:
  1. Scores depth-0 roots from prefill logits (zero extra model compute).
  2. Proposes up to n2 legal depth-2 nodes via Level0TrieDrafter (zero training)
     or EagleSidAttnDrafter (1L/2L KV-reusing attention).
  3. Runs ONE mixed-depth [D1(n1) | D2(n2)] forward pass through SGLang's live
     model_runner.model using NativeTreeAttention (zero-copy BF16 & FP8
     E4M3 KV) with per-bucket CUDA Graph capture/replay.
  4. Applies Theorem 3.1 exact verification (verify_l3_exact). On 1-pass hits (or
     strict_1pass), finishes immediately without spawning B-1 member rows or
     entering decode ticks. Otherwise runs minimal exact repair passes over only
     the uncertified parents/roots while reusing already-cached D1 KV slots.
  5. Guarantees 0 KV slot leaks via strict try/finally deallocation.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from sglang.srt.beam_search.beam_group import BeamGroup, SpecFinalSelect
from sglang.srt.beam_search.flashspec.config import (
    DEFAULT_REPAIR_BUCKETS,
    FlashSpecConfig,
    FlashSpecStats,
    select_tree_budget,
)
from sglang.srt.beam_search.flashspec.drafter import (
    BaseSidDrafter,
    EagleSidAttnDrafter,
    Level0TrieDrafter,
)
from sglang.srt.beam_search.flashspec.native_attention import NativeTreeAttention
from sglang.srt.beam_search.flashspec.tree_attention import build_tree_suffix_layout
from sglang.srt.beam_search.flashspec.verifier import verify_l3_exact
from sglang.srt.beam_search.forward_inputs import BeamForwardInputs
from sglang.srt.layers.dp_attention import DpPaddingMode
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.model_executor.forward_batch_info import (
    CaptureHiddenMode,
    ForwardBatch,
    ForwardMode,
)
from sglang.srt.model_executor.forward_context import (
    ForwardContext,
    forward_context,
)
from sglang.srt.runtime_context import get_parallel

if TYPE_CHECKING:
    from sglang.srt.beam_search.trie_constraint import BeamTrieConstraint
    from sglang.srt.managers.req import Req
    from sglang.srt.mem_cache.allocator.base import BaseTokenToKVPoolAllocator
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
    from sglang.srt.model_executor.model_runner import ModelRunner

logger = logging.getLogger(__name__)


class _TreeAttnBackendProxy:
    """Lightweight AttentionBackend proxy routing speculative tree forwards to native tree attention."""

    def __init__(self, base_backend) -> None:
        self._base = base_backend

    def __getattr__(self, name: str):
        return getattr(self._base, name)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        **kwargs,
    ) -> torch.Tensor:
        return self.forward_decode(
            q, k, v, layer, forward_batch, save_kv_cache=save_kv_cache
        )

    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
    ) -> torch.Tensor:
        if k is not None:
            assert v is not None
            if save_kv_cache:
                self._base.kv_layers.layer(layer.layer_id).store(
                    layer,
                    KVWriteLoc.for_layer(forward_batch, layer),
                    k,
                    v,
                    *self._base._kv_write_scales(layer),
                )
        out = NativeTreeAttention.forward(
            q, layer, forward_batch, self._base.kv_layers
        )
        assert out is not None
        return out


@dataclass
class _CapturedTreeBucket:
    """Lazily captured CUDA Graph and static GPU buffers for a fixed bucket size M."""

    bucket_m: int
    cascade: NativeTreeAttention
    input_ids: torch.Tensor
    positions: torch.Tensor
    out_cache_loc: torch.Tensor
    trie_levels: torch.Tensor
    req_pool_indices: torch.Tensor
    seq_lens: torch.Tensor
    forward_batch: ForwardBatch
    graph: torch.cuda.CUDAGraph
    out_logits: torch.Tensor
    out_normalizer: torch.Tensor | None


class FlashSpecBeamRunner:
    """Pluggable Tree-BSA speculative runner owned by BeamCoordinator."""

    def __init__(
        self,
        *,
        config: FlashSpecConfig,
        trie_constraint: BeamTrieConstraint | None,
        req_to_token_pool: ReqToTokenPool,
        token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
        model_runner: ModelRunner | None,
    ) -> None:
        self.config = config
        self.trie_constraint = trie_constraint
        self.req_to_token_pool = req_to_token_pool
        self.token_to_kv_pool_allocator = token_to_kv_pool_allocator
        self.model_runner = model_runner
        self.stats = FlashSpecStats()

        self._attn_proxy: _TreeAttnBackendProxy | None = None
        self._drafter: BaseSidDrafter | None = None
        self._layer_scales: dict[int, tuple[float, float]] = {}
        self._captured_buckets: dict[int, _CapturedTreeBucket] = {}
        self._eager_cascade: NativeTreeAttention | None = None
        self._is_fp8: bool = False
        self._max_prompt_len: int = 8192
        self._num_qo_heads: int = 0
        self._num_kv_heads: int = 0
        self._head_dim: int = 0
        self._q_dtype: torch.dtype = torch.bfloat16
        self._kv_dtype: torch.dtype = torch.bfloat16
        self._initialized: bool = False

        if self.trie_constraint is not None and self.model_runner is not None:
            self._init_runtime()

    def _init_runtime(self) -> None:
        mr = self.model_runner
        assert mr is not None and self.trie_constraint is not None
        device = torch.device(mr.device)
        if (
            device.type != "cuda"
            or get_parallel().tp_size != 1
            or get_parallel().pp_size != 1
            or mr.decode_attention_backend_str != "flashinfer"
            or mr.kv_cache_dtype not in (mr.dtype, torch.float8_e4m3fn)
            or mr.dtype not in (torch.float16, torch.bfloat16)
        ):
            return

        self._q_dtype = mr.dtype
        self._kv_dtype = mr.kv_cache_dtype
        self._is_fp8 = self._kv_dtype == torch.float8_e4m3fn
        self._num_qo_heads = mr.model_config.get_max_num_attention_heads() // max(
            get_parallel().attn_tp_size, 1
        )
        self._num_kv_heads = mr.model_config.get_num_kv_heads(
            max(get_parallel().attn_tp_size, 1),
            max(get_parallel().attn_dcp_size, 1),
        )
        self._head_dim = mr.model_config.head_dim
        self._max_prompt_len = min(int(self.req_to_token_pool.row_width), 16384)
        self._attn_proxy = _TreeAttnBackendProxy(mr.attn_backend)

        for module in mr.model.modules():
            if isinstance(module, RadixAttention):
                self._layer_scales[module.layer_id] = (
                    float(getattr(module, "k_scale_float", 1.0) or 1.0),
                    float(getattr(module, "v_scale_float", 1.0) or 1.0),
                )

        if self.config.draft_mode == "eagle_attn" and self.config.draft_ckpt:
            rope_theta = float(
                getattr(mr.model_config.hf_text_config, "rope_theta", 1_000_000.0)
                or 1_000_000.0
            )
            self._drafter = EagleSidAttnDrafter(
                self.trie_constraint,
                ckpt_path=self.config.draft_ckpt,
                hidden_size=mr.model_config.hidden_size,
                num_q_heads=self._num_qo_heads,
                num_kv_heads=self._num_kv_heads,
                head_dim=self._head_dim,
                rope_theta=rope_theta,
                device=device,
                dtype=self._q_dtype,
            )
        else:
            if self.config.draft_mode == "eagle_attn" and not self.config.draft_ckpt:
                logger.warning(
                    "SGLANG_BEAM_FLASHSPEC_DRAFT_MODE=eagle_attn set without "
                    "SGLANG_BEAM_FLASHSPEC_DRAFT_CKPT; falling back to level0 drafter."
                )
            self._drafter = Level0TrieDrafter(self.trie_constraint)

        self._initialized = True
        logger.info(
            "FlashSpecBeamRunner initialized (draft_mode=%s, scoring=%s, delta=%.3f, "
            "strict_1pass=%s, max_concurrency=%d, kv_dtype=%s, cuda_graph=%s)",
            self.config.draft_mode,
            self.config.scoring_mode,
            self.config.slack_delta,
            self.config.strict_1pass,
            self.config.max_concurrency,
            self._kv_dtype,
            self.config.use_cuda_graph,
        )

    @property
    def needs_prefill_hidden_states(self) -> bool:
        return self._initialized and isinstance(self._drafter, EagleSidAttnDrafter)

    def _get_embed_and_lm_head_weights(
        self,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        mr = self.model_runner
        if mr is None or self.trie_constraint is None:
            return None, None
        cfg = self.trie_constraint.config
        embed_w = None
        lm_w = None
        inner = getattr(mr.model, "model", None)
        if inner is not None and hasattr(inner, "embed_tokens"):
            ew = getattr(inner.embed_tokens, "weight", None)
            if ew is not None:
                s0 = cfg.token_start_for_depth(0)
                embed_w = ew[s0 : s0 + cfg.codebook_size]
        lm_head = getattr(mr.model, "lm_head", None)
        if lm_head is not None and hasattr(lm_head, "weight"):
            lw = lm_head.weight
            s1 = cfg.token_start_for_depth(1)
            lm_w = lw[s1 : s1 + cfg.codebook_size]
        return embed_w, lm_w

    def _gather_prompt_kv_for_drafter(
        self, prompt_slots: torch.Tensor
    ) -> dict[int, tuple[torch.Tensor, torch.Tensor]] | None:
        if (
            not isinstance(self._drafter, EagleSidAttnDrafter)
            or self.model_runner is None
        ):
            return None
        kv_layers = self.model_runner.attn_backend.kv_layers
        slots = prompt_slots.long()
        out: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for lid in self._drafter.kv_layers:
            k_buf, v_buf = kv_layers.read(lid).kv()
            pk = k_buf[slots]
            pv = v_buf[slots]
            if pk.dtype == torch.float8_e4m3fn:
                ks, vs = self._layer_scales.get(lid, (1.0, 1.0))
                pk = pk.to(torch.bfloat16) * ks
                pv = pv.to(torch.bfloat16) * vs
            out[lid] = (pk, pv)
        return out

    def _is_eligible(self, group: BeamGroup, num_live_groups: int) -> bool:
        if not self.config.enabled or not self._initialized or not group.flashspec_greedy:
            return False
        if self.trie_constraint is None or self.model_runner is None:
            return False
        if self.trie_constraint.config.num_codebooks != 3 or group.max_new_tokens != 3:
            return False
        if get_parallel().tp_size != 1 or get_parallel().pp_size != 1:
            return False
        if num_live_groups > self.config.max_concurrency:
            return False
        if group.prompt_len <= 0 or group.prompt_len > self._max_prompt_len:
            return False
        if self.model_runner.decode_attention_backend_str != "flashinfer":
            return False
        return self.model_runner.sliding_window_size is None

    def _score_codebook_topk(
        self,
        logits: torch.Tensor,  # [rows, codebook_size] or [rows, vocab_size]
        prefix_codes: torch.Tensor,  # [rows, depth]
        depth: int,
        num_candidates: int,
        normalizer: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Score valid children under FR-full (exact SGLang) or FR-legal."""
        assert self.trie_constraint is not None
        if self.config.scoring_mode == "fr-full":
            return self.trie_constraint.topk_logprobs(
                [logits],
                prefix_codes,
                depth,
                num_candidates,
                normalizers=[normalizer] if normalizer is not None else None,
            )

        # FR-legal: log_softmax restricted to valid trie children at this depth.
        cfg = self.trie_constraint.config
        size = cfg.codebook_size
        token_start = cfg.token_start_for_depth(depth)
        x = logits.float()
        if x.shape[1] != size:
            x = x[:, token_start : token_start + size]
        masks = self.trie_constraint.valid_child_mask(prefix_codes, depth)
        masked = x.masked_fill(~masks, float("-inf"))
        logp = F.log_softmax(masked, dim=-1).masked_fill(~masks, float("-inf"))
        k = min(num_candidates, size)
        vals, codes = torch.topk(logp, k, dim=-1, largest=True, sorted=True)
        fallback = masks.to(torch.int64).argmax(dim=-1, keepdim=True)
        codes = torch.where(torch.isneginf(vals), fallback, codes)
        return vals, codes + token_start

    def _build_forward_batch(
        self,
        *,
        batch_size: int,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        out_cache_loc: torch.Tensor,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        trie_levels: torch.Tensor,
        tree_attention_metadata,
        can_run_graph: bool,
    ) -> ForwardBatch:
        mr = self.model_runner
        assert mr is not None and self._attn_proxy is not None
        device = input_ids.device
        global_num_tokens_cpu = [batch_size]
        global_num_tokens_gpu = torch.tensor(
            global_num_tokens_cpu, dtype=torch.int64, device=device
        )
        fb = ForwardBatch(
            forward_mode=ForwardMode.DECODE,
            batch_size=batch_size,
            input_ids=input_ids,
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            seq_lens_cpu=torch.ones(batch_size, dtype=torch.int32),
            orig_seq_lens=seq_lens,
            out_cache_loc=out_cache_loc,
            seq_lens_sum=batch_size,
            return_logprob=False,
            positions=positions,
            global_num_tokens_gpu=global_num_tokens_gpu,
            global_num_tokens_for_logprob_gpu=global_num_tokens_gpu,
            dp_padding_mode=DpPaddingMode.get_default_mode_in_cuda_graph(
                global_num_tokens_cpu
            ),
            global_dp_buffer_len=batch_size,
            global_num_tokens_cpu=global_num_tokens_cpu,
            can_run_decode_cuda_graph=can_run_graph,
            spec_algorithm=mr.spec_algorithm,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            beam=BeamForwardInputs(
                trie_levels=trie_levels,
                tree_attention_metadata=tree_attention_metadata,
                skip_beam_normalizer=(self.config.scoring_mode == "fr-legal"),
            ),
        )
        mr.runner_ids.bind_runner_slots(fb)
        return fb

    @torch.inference_mode()
    def _run_tree_forward(
        self,
        *,
        bucket_m: int,
        prompt_slots: torch.Tensor,
        input_ids: torch.Tensor,  # [bucket_m] int64
        positions: torch.Tensor,  # [bucket_m] int64
        out_cache_loc: torch.Tensor,  # [bucket_m] int64
        trie_levels: torch.Tensor,  # [bucket_m] int64
        suffix_indptr: torch.Tensor,  # [bucket_m + 1] int32
        suffix_indices: torch.Tensor,  # [total_suffix] int32
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        mr = self.model_runner
        assert mr is not None
        device = input_ids.device

        use_cg = (
            self.config.use_cuda_graph
            and device.type == "cuda"
            and int(prompt_slots.numel()) <= self._max_prompt_len
        )

        if use_cg:
            entry = self._captured_buckets.get(bucket_m)
            if entry is not None:
                entry.input_ids.copy_(input_ids)
                entry.positions.copy_(positions)
                entry.out_cache_loc.copy_(out_cache_loc)
                entry.trie_levels.copy_(trie_levels)
                entry.cascade.plan_tree(
                    prompt_slots=prompt_slots,
                    suffix_kv_indptr=suffix_indptr,
                    suffix_kv_indices=suffix_indices,
                    num_rows=bucket_m,
                )
                entry.graph.replay()
                self.stats.graph_replays += 1
                norm = (
                    entry.out_normalizer.clone()
                    if entry.out_normalizer is not None
                    else None
                )
                return entry.out_logits.clone(), norm

            # Lazily capture a CUDA Graph for this bucket size on first live call.
            try:
                cascade = NativeTreeAttention(
                    num_qo_heads=self._num_qo_heads,
                    num_kv_heads=self._num_kv_heads,
                    head_dim=self._head_dim,
                    q_dtype=self._q_dtype,
                    kv_dtype=self._kv_dtype,
                    device=device,
                    max_rows=bucket_m,
                    max_prompt_len=self._max_prompt_len,
                    max_suffix_len=4,
                    use_tensor_cores=mr.attn_backend.decode_use_tensor_cores,
                    use_cuda_graph=True,
                )
                s_input_ids = input_ids.clone()
                s_positions = positions.clone()
                s_out_cache_loc = out_cache_loc.clone()
                s_trie_levels = trie_levels.clone()
                s_req_pool = torch.zeros(bucket_m, dtype=torch.int32, device=device)
                s_seq_lens = torch.ones(bucket_m, dtype=torch.int32, device=device)

                meta = cascade.plan_tree(
                    prompt_slots=prompt_slots,
                    suffix_kv_indptr=suffix_indptr,
                    suffix_kv_indices=suffix_indices,
                    num_rows=bucket_m,
                )
                fb = self._build_forward_batch(
                    batch_size=bucket_m,
                    input_ids=s_input_ids,
                    positions=s_positions,
                    out_cache_loc=s_out_cache_loc,
                    req_pool_indices=s_req_pool,
                    seq_lens=s_seq_lens,
                    trie_levels=s_trie_levels,
                    tree_attention_metadata=meta,
                    can_run_graph=True,
                )

                # Warmup before capture (writes idempotently to valid temp KV slots).
                with (
                    mr.model_context(),
                    forward_context(ForwardContext(attn_backend=self._attn_proxy)),
                ):
                    for _ in range(2):
                        _ = mr.model.forward(s_input_ids, s_positions, fb)
                    torch.cuda.synchronize(device)

                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        logits_out = mr.model.forward(s_input_ids, s_positions, fb)
                torch.cuda.synchronize(device)

                # Replay once with live inputs to guarantee clean output values.
                cascade.plan_tree(
                    prompt_slots=prompt_slots,
                    suffix_kv_indptr=suffix_indptr,
                    suffix_kv_indices=suffix_indices,
                    num_rows=bucket_m,
                )
                graph.replay()
                self.stats.graph_replays += 1

                entry = _CapturedTreeBucket(
                    bucket_m=bucket_m,
                    cascade=cascade,
                    input_ids=s_input_ids,
                    positions=s_positions,
                    out_cache_loc=s_out_cache_loc,
                    trie_levels=s_trie_levels,
                    req_pool_indices=s_req_pool,
                    seq_lens=s_seq_lens,
                    forward_batch=fb,
                    graph=graph,
                    out_logits=logits_out.next_token_logits,
                    out_normalizer=logits_out.beam_normalizer,
                )
                self._captured_buckets[bucket_m] = entry
                norm = (
                    entry.out_normalizer.clone()
                    if entry.out_normalizer is not None
                    else None
                )
                return entry.out_logits.clone(), norm
            except RuntimeError as exc:
                logger.warning(
                    "FlashSpec CUDA-Graph capture failed for bucket M=%d (%s); "
                    "falling back to eager native tree attention.",
                    bucket_m,
                    exc,
                )

        # Eager native tree attention path (always supported, zero capture cost).
        if self._eager_cascade is None:
            self._eager_cascade = NativeTreeAttention(
                num_qo_heads=self._num_qo_heads,
                num_kv_heads=self._num_kv_heads,
                head_dim=self._head_dim,
                q_dtype=self._q_dtype,
                kv_dtype=self._kv_dtype,
                device=device,
                max_rows=max(bucket_m, 1024),
                max_prompt_len=self._max_prompt_len,
                max_suffix_len=4,
                use_tensor_cores=mr.attn_backend.decode_use_tensor_cores,
                use_cuda_graph=False,
            )
        meta = self._eager_cascade.plan_tree(
            prompt_slots=prompt_slots,
            suffix_kv_indptr=suffix_indptr,
            suffix_kv_indices=suffix_indices,
            num_rows=bucket_m,
        )
        fb = self._build_forward_batch(
            batch_size=bucket_m,
            input_ids=input_ids,
            positions=positions,
            out_cache_loc=out_cache_loc,
            req_pool_indices=torch.zeros(bucket_m, dtype=torch.int32, device=device),
            seq_lens=torch.ones(bucket_m, dtype=torch.int32, device=device),
            trie_levels=trie_levels,
            tree_attention_metadata=meta,
            can_run_graph=False,
        )
        with (
            mr.model_context(),
            forward_context(ForwardContext(attn_backend=self._attn_proxy)),
        ):
            logits_out = mr.model.forward(input_ids, positions, fb)
        return logits_out.next_token_logits, logits_out.beam_normalizer

    @staticmethod
    def _snap_repair_bucket(n: int) -> int:
        for b in DEFAULT_REPAIR_BUCKETS:
            if n <= b:
                return b
        return n

    def _alloc_temp_slots(
        self, count: int, allocated: list[torch.Tensor]
    ) -> torch.Tensor | None:
        slots = self.token_to_kv_pool_allocator.alloc(count)
        if slots is None:
            return None
        allocated.append(slots)
        return slots

    @torch.inference_mode()
    def try_speculate_prefill(
        self,
        *,
        req: Req,
        group: BeamGroup,
        leader_logits: torch.Tensor,  # [1, codebook_size or vocab_size]
        leader_normalizer: torch.Tensor | None,  # [1, 2] or None
        leader_hidden_states: torch.Tensor | None,  # [1, H] or None
        num_live_groups: int,
    ) -> SpecFinalSelect | None:
        """Attempt 1-Pass (+ exact repair) FlashSpec execution at prefill relay.

        Returns SpecFinalSelect if handled speculatively, or None to fall back
        cleanly to stock SGLang beam decoding.
        """
        if not self._is_eligible(group, num_live_groups):
            self.stats.fallback_requests += 1
            return None

        assert self.trie_constraint is not None and self._drafter is not None
        cfg = self.trie_constraint.config
        V = cfg.codebook_size
        s0 = cfg.token_start_for_depth(0)
        s1 = cfg.token_start_for_depth(1)
        device = leader_logits.device
        beam_width = group.beam_width
        num_return = group.num_return
        prompt_len = group.prompt_len

        # 0) Depth-0 root candidates from prefill logits (exact match to stock SGLang).
        empty_prefix = torch.empty((1, 0), dtype=torch.int64, device=device)
        root_vals, root_toks = self._score_codebook_topk(
            leader_logits, empty_prefix, 0, beam_width, leader_normalizer
        )
        root_vals = root_vals[0]  # [<= B]
        root_toks = root_toks[0]  # [<= B]
        valid_root_mask = torch.isfinite(root_vals)
        root_vals = root_vals[valid_root_mask]
        root_toks = root_toks[valid_root_mask]
        num_roots = int(root_vals.numel())
        if num_roots == 0:
            self.stats.fallback_requests += 1
            return None
        root_a_codes = root_toks - s0

        budget = select_tree_budget(
            beam_width=beam_width,
            num_return=num_return,
            available_roots=num_roots,
            is_fp8=self._is_fp8,
        )
        n1 = budget.n1
        bucket_m = budget.bucket_m

        if self.token_to_kv_pool_allocator.available_size() < bucket_m + 32:
            self.stats.fallback_requests += 1
            return None

        prompt_slots = self.req_to_token_pool.req_to_token[
            req.kv.req_pool_idx, :prompt_len
        ].contiguous()

        d1_a_codes = root_a_codes[:n1]
        d1_scores = root_vals[:n1]
        d1_tokens = root_toks[:n1]

        # 1) Draft up to n2_cap legal depth-2 nodes.
        embed_w, lm_w1 = (None, None)
        prompt_kv = None
        if (
            isinstance(self._drafter, EagleSidAttnDrafter)
            and leader_hidden_states is not None
        ):
            embed_w, lm_w1 = self._get_embed_and_lm_head_weights()
            prompt_kv = self._gather_prompt_kv_for_drafter(prompt_slots)

        proposal = self._drafter.propose_d2(
            d1_a_codes=d1_a_codes,
            d1_root_scores=d1_scores,
            n2_budget=budget.n2_cap,
            prompt_token_ids=req.origin_input_ids,
            h_last=leader_hidden_states,
            prompt_kv_by_layer=prompt_kv,
            root_embed_table=embed_w,
            lm_head_d1_weight=lm_w1,
        )
        self.stats.eagle_drafts += int(proposal.used_eagle)
        n2 = int(proposal.b_codes.numel())
        active_m = n1 + n2
        assert active_m <= bucket_m

        allocated_chunks: list[torch.Tensor] = []
        try:
            # 2) Pass 1: single 28-layer [D1(n1) | D2(n2) | pad] Tree-BSA forward.
            p1_slots = self._alloc_temp_slots(bucket_m, allocated_chunks)
            if p1_slots is None:
                self.stats.fallback_requests += 1
                return None

            pad_m = bucket_m - active_m
            input_ids = torch.full((bucket_m,), s0, dtype=torch.int64, device=device)
            input_ids[:n1] = d1_tokens
            if n2 > 0:
                input_ids[n1:active_m] = proposal.b_token_ids

            positions = torch.full(
                (bucket_m,), prompt_len, dtype=torch.int64, device=device
            )
            if n2 > 0:
                positions[n1:active_m] = prompt_len + 1

            trie_levels = torch.ones(bucket_m, dtype=torch.int64, device=device)
            if n2 > 0:
                trie_levels[n1:active_m] = 2

            d1_slots = p1_slots[:n1]
            d2_slots = p1_slots[n1:active_m] if n2 > 0 else None
            d2_parent_slots = d1_slots[proposal.parent_d1_idx] if n2 > 0 else None
            pad_slots = p1_slots[active_m:] if pad_m > 0 else None
            s_indptr, s_indices = build_tree_suffix_layout(
                d1_slots=d1_slots,
                d2_slots=d2_slots,
                d2_parent_slots=d2_parent_slots,
                pad_slots=pad_slots,
            )

            logits_p1, norm_p1 = self._run_tree_forward(
                bucket_m=bucket_m,
                prompt_slots=prompt_slots,
                input_ids=input_ids,
                positions=positions,
                out_cache_loc=p1_slots,
                trie_levels=trie_levels,
                suffix_indptr=s_indptr,
                suffix_indices=s_indices,
            )
            self.stats.total_draft_nodes += active_m

            # Map root index -> D1 KV slot (for reuse in repair passes).
            d1_slot_by_root = torch.full(
                (num_roots,), -1, dtype=p1_slots.dtype, device=device
            )
            d1_slot_by_root[:n1] = d1_slots

            # 3) Exact D1 child scoring -> top-B (a, b) beam frontier.
            k_d1_row = min(beam_width, V)
            d1_lp, d1_tok = self._score_codebook_topk(
                logits_p1[:n1],
                d1_a_codes[:, None],
                1,
                k_d1_row,
                norm_p1[:n1] if norm_p1 is not None else None,
            )
            d1_cand_scores = d1_scores.unsqueeze(1) + d1_lp  # [n1, k_d1_row]
            d1_cand_b = d1_tok - s1  # [n1, k_d1_row]
            d1_cand_root_idx = (
                torch.arange(n1, dtype=torch.int64, device=device)
                .unsqueeze(1)
                .expand_as(d1_cand_b)
            )

            def _select_beam_pairs(
                scores_2d: torch.Tensor,
                root_idx_2d: torch.Tensor,
                b_2d: torch.Tensor,
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                flat_s = scores_2d.reshape(-1)
                flat_r = root_idx_2d.reshape(-1)
                flat_b = b_2d.reshape(-1)
                fin = torch.isfinite(flat_s)
                fs = flat_s[fin]
                fr = flat_r[fin]
                fb = flat_b[fin]
                take = min(beam_width, int(fs.numel()))
                top_s, idx = torch.topk(fs, take, largest=True, sorted=True)
                top_r = fr[idx]
                top_b = fb[idx]
                top_a = root_a_codes[top_r]
                return top_s, top_r, top_a, top_b

            bp_scores, bp_root_idx, bp_a, bp_b = _select_beam_pairs(
                d1_cand_scores, d1_cand_root_idx, d1_cand_b
            )
            bp_keys = bp_a * V + bp_b  # [B_pair]

            # Match drafted D2 rows against exact width-B beam pairs.
            num_bp = int(bp_keys.numel())
            bp_drafted = torch.zeros(num_bp, dtype=torch.bool, device=device)
            leaf_scores_list: list[torch.Tensor] = []
            leaf_tokens_list: list[torch.Tensor] = []

            if n2 > 0 and num_bp > 0:
                prop_keys = proposal.a_codes * V + proposal.b_codes  # [n2]
                sorted_bp_keys, sort_perm = torch.sort(bp_keys)
                pos_in_sorted = torch.searchsorted(sorted_bp_keys, prop_keys)
                safe_pos = pos_in_sorted.clamp_max(num_bp - 1)
                matched = (pos_in_sorted < num_bp) & (
                    sorted_bp_keys[safe_pos] == prop_keys
                )

                if bool(matched.any().item()):
                    matched_d2_rows = torch.nonzero(matched, as_tuple=False).squeeze(-1)
                    matched_bp_idx = sort_perm[safe_pos[matched]]
                    # Deduplicate in case a drafter proposed duplicate pairs.
                    bp_drafted[matched_bp_idx] = True

                    d2_logits_m = logits_p1[n1 + matched_d2_rows]
                    d2_norm_m = (
                        norm_p1[n1 + matched_d2_rows] if norm_p1 is not None else None
                    )
                    prefix_ab = torch.stack(
                        [bp_a[matched_bp_idx], bp_b[matched_bp_idx]], dim=1
                    )
                    k_leaf_row = min(num_return, V)
                    c_lp, c_tok = self._score_codebook_topk(
                        d2_logits_m, prefix_ab, 2, k_leaf_row, d2_norm_m
                    )
                    parent_s = bp_scores[matched_bp_idx].unsqueeze(1)
                    s2_vals = parent_s + c_lp  # [m, k_leaf_row]
                    m_cnt, kc = s2_vals.shape
                    tok_a = (bp_a[matched_bp_idx] + s0).unsqueeze(1).expand(m_cnt, kc)
                    tok_b = (bp_b[matched_bp_idx] + s1).unsqueeze(1).expand(m_cnt, kc)
                    leaf_scores_list.append(s2_vals.reshape(-1))
                    leaf_tokens_list.append(
                        torch.stack([tok_a, tok_b, c_tok], dim=-1).reshape(-1, 3)
                    )

            eval_leaf_scores = (
                torch.cat(leaf_scores_list)
                if leaf_scores_list
                else torch.empty(0, dtype=torch.float32, device=device)
            )
            eval_leaf_tokens = (
                torch.cat(leaf_tokens_list, dim=0)
                if leaf_tokens_list
                else torch.empty((0, 3), dtype=torch.int64, device=device)
            )

            # 4) Theorem 3.1 Verification.
            unexp_root_idx = torch.arange(
                n1, num_roots, dtype=torch.int64, device=device
            )
            unexp_root_scores = root_vals[n1:]
            ver = verify_l3_exact(
                unexpanded_root_scores=unexp_root_scores,
                unexpanded_root_indices=unexp_root_idx,
                beam_pair_scores=bp_scores,
                beam_pair_drafted=bp_drafted,
                evaluated_leaf_scores=eval_leaf_scores,
                k=num_return,
                delta=self.config.slack_delta,
            )

            self.stats.spec_requests += 1

            if ver.certified or self.config.strict_1pass:
                if ver.certified:
                    self.stats.one_pass_hits += 1
                if ver.top_leaf_indices.numel() == 0:
                    self.stats.fallback_requests += 1
                    self.stats.spec_requests -= 1
                    return None
                return SpecFinalSelect(
                    tokens_matrix=eval_leaf_tokens[ver.top_leaf_indices],
                    cum_logprobs=ver.top_leaf_scores,
                )

            # 5) Minimal Exact Repair Pass(es).
            # 5a) Rare D1 root repair (only if unexpanded roots in [n1, B) exceed tau_k - delta).
            if ver.missing_d1_roots:
                self.stats.d1_repair_passes += 1
                miss_r = torch.tensor(
                    ver.missing_d1_roots, dtype=torch.int64, device=device
                )
                nr = int(miss_r.numel())
                r_bucket = self._snap_repair_bucket(nr)
                r_slots = self._alloc_temp_slots(r_bucket, allocated_chunks)
                if r_slots is None:
                    self.stats.fallback_requests += 1
                    self.stats.spec_requests -= 1
                    return None
                r_ids = torch.full((r_bucket,), s0, dtype=torch.int64, device=device)
                r_ids[:nr] = root_toks[miss_r]
                r_pos = torch.full(
                    (r_bucket,), prompt_len, dtype=torch.int64, device=device
                )
                r_lvl = torch.ones(r_bucket, dtype=torch.int64, device=device)
                r_indptr, r_indices = build_tree_suffix_layout(
                    d1_slots=r_slots[:nr],
                    d2_slots=None,
                    d2_parent_slots=None,
                    pad_slots=r_slots[nr:] if r_bucket > nr else None,
                )
                r_logits, r_norm = self._run_tree_forward(
                    bucket_m=r_bucket,
                    prompt_slots=prompt_slots,
                    input_ids=r_ids,
                    positions=r_pos,
                    out_cache_loc=r_slots,
                    trie_levels=r_lvl,
                    suffix_indptr=r_indptr,
                    suffix_indices=r_indices,
                )
                self.stats.total_repair_nodes += nr
                d1_slot_by_root[miss_r] = r_slots[:nr]

                miss_a = root_a_codes[miss_r]
                r_lp, r_tok = self._score_codebook_topk(
                    r_logits[:nr],
                    miss_a[:, None],
                    1,
                    k_d1_row,
                    r_norm[:nr] if r_norm is not None else None,
                )
                r_cand_s = root_vals[miss_r].unsqueeze(1) + r_lp
                r_cand_b = r_tok - s1
                r_cand_r = miss_r.unsqueeze(1).expand_as(r_cand_b)

                # Re-select global top-B beam pairs combining original + repaired roots.
                all_s = torch.cat([d1_cand_scores, r_cand_s], dim=0)
                all_r = torch.cat([d1_cand_root_idx, r_cand_r], dim=0)
                all_b = torch.cat([d1_cand_b, r_cand_b], dim=0)
                bp_scores, bp_root_idx, bp_a, bp_b = _select_beam_pairs(
                    all_s, all_r, all_b
                )
                bp_keys = bp_a * V + bp_b
                num_bp = int(bp_keys.numel())
                bp_drafted = torch.zeros(num_bp, dtype=torch.bool, device=device)
                leaf_scores_list = []
                leaf_tokens_list = []
                if n2 > 0 and num_bp > 0:
                    prop_keys = proposal.a_codes * V + proposal.b_codes
                    sorted_bp_keys, sort_perm = torch.sort(bp_keys)
                    pos_in_sorted = torch.searchsorted(sorted_bp_keys, prop_keys)
                    safe_pos = pos_in_sorted.clamp_max(num_bp - 1)
                    matched = (pos_in_sorted < num_bp) & (
                        sorted_bp_keys[safe_pos] == prop_keys
                    )
                    if bool(matched.any().item()):
                        matched_d2_rows = torch.nonzero(
                            matched, as_tuple=False
                        ).squeeze(-1)
                        matched_bp_idx = sort_perm[safe_pos[matched]]
                        bp_drafted[matched_bp_idx] = True
                        d2_logits_m = logits_p1[n1 + matched_d2_rows]
                        d2_norm_m = (
                            norm_p1[n1 + matched_d2_rows]
                            if norm_p1 is not None
                            else None
                        )
                        prefix_ab = torch.stack(
                            [bp_a[matched_bp_idx], bp_b[matched_bp_idx]], dim=1
                        )
                        k_leaf_row = min(num_return, V)
                        c_lp, c_tok = self._score_codebook_topk(
                            d2_logits_m, prefix_ab, 2, k_leaf_row, d2_norm_m
                        )
                        s2_vals = bp_scores[matched_bp_idx].unsqueeze(1) + c_lp
                        m_cnt, kc = s2_vals.shape
                        tok_a = (
                            (bp_a[matched_bp_idx] + s0).unsqueeze(1).expand(m_cnt, kc)
                        )
                        tok_b = (
                            (bp_b[matched_bp_idx] + s1).unsqueeze(1).expand(m_cnt, kc)
                        )
                        leaf_scores_list.append(s2_vals.reshape(-1))
                        leaf_tokens_list.append(
                            torch.stack([tok_a, tok_b, c_tok], dim=-1).reshape(-1, 3)
                        )
                eval_leaf_scores = (
                    torch.cat(leaf_scores_list)
                    if leaf_scores_list
                    else torch.empty(0, dtype=torch.float32, device=device)
                )
                ver = verify_l3_exact(
                    unexpanded_root_scores=torch.empty(
                        0, dtype=torch.float32, device=device
                    ),
                    unexpanded_root_indices=torch.empty(
                        0, dtype=torch.int64, device=device
                    ),
                    beam_pair_scores=bp_scores,
                    beam_pair_drafted=bp_drafted,
                    evaluated_leaf_scores=eval_leaf_scores,
                    k=num_return,
                    delta=self.config.slack_delta,
                )

            # 5b) D2 repair pass for uncertified beam pairs (reuses cached D1 KV slots!).
            if ver.missing_d2_pairs:
                self.stats.d2_repair_passes += 1
                miss_p = torch.tensor(
                    ver.missing_d2_pairs, dtype=torch.int64, device=device
                )
                nm = int(miss_p.numel())
                m_bucket = self._snap_repair_bucket(nm)
                m_slots = self._alloc_temp_slots(m_bucket, allocated_chunks)
                if m_slots is None:
                    self.stats.fallback_requests += 1
                    self.stats.spec_requests -= 1
                    return None

                m_ids = torch.full((m_bucket,), s1, dtype=torch.int64, device=device)
                m_ids[:nm] = bp_b[miss_p] + s1
                m_pos = torch.full(
                    (m_bucket,), prompt_len + 1, dtype=torch.int64, device=device
                )
                m_lvl = torch.full((m_bucket,), 2, dtype=torch.int64, device=device)
                parent_d1_slots = d1_slot_by_root[bp_root_idx[miss_p]]
                m_indptr, m_indices = build_tree_suffix_layout(
                    d1_slots=torch.empty(0, dtype=m_slots.dtype, device=device),
                    d2_slots=m_slots[:nm],
                    d2_parent_slots=parent_d1_slots,
                    pad_slots=m_slots[nm:] if m_bucket > nm else None,
                )

                m_logits, m_norm = self._run_tree_forward(
                    bucket_m=m_bucket,
                    prompt_slots=prompt_slots,
                    input_ids=m_ids,
                    positions=m_pos,
                    out_cache_loc=m_slots,
                    trie_levels=m_lvl,
                    suffix_indptr=m_indptr,
                    suffix_indices=m_indices,
                )
                self.stats.total_repair_nodes += nm

                prefix_ab = torch.stack([bp_a[miss_p], bp_b[miss_p]], dim=1)
                k_leaf_row = min(num_return, V)
                c_lp, c_tok = self._score_codebook_topk(
                    m_logits[:nm],
                    prefix_ab,
                    2,
                    k_leaf_row,
                    m_norm[:nm] if m_norm is not None else None,
                )
                s2_rep = bp_scores[miss_p].unsqueeze(1) + c_lp
                m_cnt, kc = s2_rep.shape
                tok_a = (bp_a[miss_p] + s0).unsqueeze(1).expand(m_cnt, kc)
                tok_b = (bp_b[miss_p] + s1).unsqueeze(1).expand(m_cnt, kc)
                leaf_scores_list.append(s2_rep.reshape(-1))
                leaf_tokens_list.append(
                    torch.stack([tok_a, tok_b, c_tok], dim=-1).reshape(-1, 3)
                )

            all_leaf_scores = torch.cat(leaf_scores_list)
            all_leaf_tokens = torch.cat(leaf_tokens_list, dim=0)
            fin = torch.isfinite(all_leaf_scores)
            fin_scores = all_leaf_scores[fin]
            fin_tokens = all_leaf_tokens[fin]
            take = min(num_return, int(fin_scores.numel()))
            if take == 0:
                self.stats.fallback_requests += 1
                self.stats.spec_requests -= 1
                return None
            top_scores, top_idx = torch.topk(
                fin_scores, take, largest=True, sorted=True
            )
            return SpecFinalSelect(
                tokens_matrix=fin_tokens[top_idx],
                cum_logprobs=top_scores,
            )
        finally:
            for chunk in allocated_chunks:
                self.token_to_kv_pool_allocator.free(chunk)
