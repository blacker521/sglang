# Copyright 2026 SGLang Team
# SPDX-License-Identifier: Apache-2.0
"""Tree verification with the same attention families as serial beam search.

Only the slot indices are staged. KV data stays in the target model's pool.
The graph owns all pointers, including the changing prompt/suffix layout.
"""

from __future__ import annotations

import torch
from sglang.kernels.ops.attention.beam_shared_context_variable_width import (
    BEAMS_PER_TILE,
    HEADER_FIELDS,
    TILE_FIELDS,
    pack_layout,
    shared_context_attention_variable_width,
    split_layout,
)


class NativeTreeAttention:
    def __init__(
        self,
        *,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        q_dtype,
        kv_dtype,
        device,
        max_rows,
        max_prompt_len,
        max_suffix_len=4,
        use_cuda_graph=True,
        use_tensor_cores=True,
    ):
        self.shape = (num_qo_heads, num_kv_heads, head_dim)
        self.q_dtype = q_dtype
        self.kv_dtype = kv_dtype
        self.capacity = max_rows
        self.max_prompt_len = max_prompt_len
        self.max_suffix_len = max_suffix_len
        self.graph = use_cuda_graph
        self.device = device
        self.rows = torch.arange(max_rows, device=device, dtype=torch.int32)
        self.columns = torch.arange(max_suffix_len, device=device, dtype=torch.int32)
        self.decode = None
        if kv_dtype == torch.float8_e4m3fn:
            import flashinfer

            self.workspace = torch.empty(64 << 20, device=device, dtype=torch.uint8)
            buffers = {}
            if use_cuda_graph:
                buffers = {
                    "paged_kv_indptr_buffer": self._ints(max_rows + 1),
                    "paged_kv_indices_buffer": self._ints(
                        max_rows * (max_prompt_len + max_suffix_len)
                    ),
                    "paged_kv_last_page_len_buffer": self._ints(max_rows),
                }
            self.decode = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                self.workspace,
                kv_layout="NHD",
                backend="fa2",
                use_cuda_graph=use_cuda_graph,
                use_tensor_cores=use_tensor_cores,
                **buffers,
            )
        else:
            tiles = (max_rows + BEAMS_PER_TILE - 1) // BEAMS_PER_TILE
            self.layout = self._ints(HEADER_FIELDS + TILE_FIELDS * tiles)
            self.parts = split_layout(self.layout, plan_len=0)
            self.table = self._ints(max_rows, max_prompt_len + max_suffix_len)
            self.lengths = self._ints(max_rows)

    def _ints(self, *shape):
        return torch.empty(shape, dtype=torch.int32, device=self.device)

    def plan_tree(self, *, prompt_slots, suffix_kv_indptr, suffix_kv_indices, num_rows):
        p = prompt_slots.numel()
        if (
            p > self.max_prompt_len
            or num_rows > self.capacity
            or (self.graph and num_rows != self.capacity)
        ):
            raise ValueError("Tree does not fit the attention bucket")
        self.num_rows = num_rows
        rows = self.rows[:num_rows]
        ptr = suffix_kv_indptr.to(device=self.device, dtype=torch.int32)
        suffix = suffix_kv_indices.to(device=self.device, dtype=torch.int32)
        lengths = ptr[1:] - ptr[:-1]
        # Each row's suffix is a contiguous list of ancestors ending at itself.
        if self.decode is not None:
            full_ptr = (
                ptr
                + torch.arange(num_rows + 1, device=self.device, dtype=torch.int32) * p
            )
            indices = self._ints(num_rows * p + suffix.numel())
            prompt_idx = (
                full_ptr[:-1, None] + torch.arange(p, device=self.device)[None, :]
            )
            indices[prompt_idx] = prompt_slots.int()
            owners = torch.repeat_interleave(rows, lengths, output_size=suffix.numel())
            indices[
                torch.arange(suffix.numel(), device=self.device) + (owners + 1) * p
            ] = suffix
            self.decode.plan(
                full_ptr.cpu(),
                indices,
                torch.ones(num_rows, dtype=torch.int32),
                *self.shape,
                1,
                q_data_type=self.q_dtype,
                data_type=self.kv_dtype,
            )
        else:
            # Only the leader's prompt indices are read by the shared-context kernel.
            self.table[0, :p].copy_(prompt_slots)
            starts = ptr[:-1, None] + self.columns[None, :]
            self.table[:num_rows, p : p + self.max_suffix_len].copy_(
                suffix[starts.clamp_max(suffix.numel() - 1)]
            )
            self.lengths[:num_rows].copy_(p + lengths)
            first = range(0, num_rows, BEAMS_PER_TILE)
            n = len(first)
            layout = pack_layout(
                num_rows=num_rows,
                leader_rows=[0] * n,
                first_member_rows=[1] * n,
                num_members=[num_rows - 1] * n,
                prompt_lens=[p] * n,
                first_beams=first,
            )
            self.layout[: len(layout)].copy_(torch.from_numpy(layout))
        return self

    @staticmethod
    def forward(q, layer, forward_batch, kv_layers):
        meta = forward_batch.beam.tree_attention_metadata
        kv = kv_layers.read(layer.layer_id).kv()
        q = q.contiguous().view(meta.num_rows, layer.tp_q_head_num, layer.head_dim)
        if meta.decode is not None:
            out = meta.decode.forward(
                q,
                kv,
                sm_scale=layer.scaling,
                logits_soft_cap=layer.logit_cap,
                k_scale=layer.k_scale_float,
                v_scale=layer.v_scale_float,
            )
        else:
            parts = meta.parts
            out = shared_context_attention_variable_width(
                q,
                *kv,
                meta.table,
                meta.rows,
                meta.lengths,
                parts.tile_count,
                parts.row_count,
                parts.tiles,
                softmax_scale=layer.scaling,
            )
        return out.view(meta.num_rows, -1)
