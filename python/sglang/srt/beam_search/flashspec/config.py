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
"""Configuration, cu130 cliff-free bucket selection, and telemetry for FlashSpec."""

from __future__ import annotations

from dataclasses import dataclass

from sglang.srt.environ import envs

# Cliff-free token-count buckets measured on RTX 5090 (sm_120a / cu130):
# BF16 stays flat up to 192 / 256 / 320; FP8 stays flat up to 256 / 384.
DEFAULT_TREE_BUCKETS_BF16: tuple[int, ...] = (64, 128, 192, 256, 320)
DEFAULT_TREE_BUCKETS_FP8: tuple[int, ...] = (64, 128, 192, 256, 320, 384)
DEFAULT_REPAIR_BUCKETS: tuple[int, ...] = (32, 64, 128, 256, 512)


@dataclass(frozen=True)
class FlashSpecConfig:
    """Immutable configuration resolved from SGLang Envs descriptors."""

    enabled: bool = False
    draft_mode: str = "level0"  # "level0" | "eagle_attn"
    draft_ckpt: str | None = None
    slack_delta: float = 0.0
    strict_1pass: bool = False
    max_concurrency: int = 2
    scoring_mode: str = "fr-full"  # "fr-full" | "fr-legal"
    use_cuda_graph: bool = True

    def __post_init__(self) -> None:
        if self.draft_mode not in ("level0", "eagle_attn"):
            raise ValueError(
                f"Invalid SGLANG_BEAM_FLASHSPEC_DRAFT_MODE={self.draft_mode!r}; "
                'expected "level0" or "eagle_attn".'
            )
        if self.scoring_mode not in ("fr-full", "fr-legal"):
            raise ValueError(
                f"Invalid SGLANG_BEAM_FLASHSPEC_SCORING_MODE={self.scoring_mode!r}; "
                'expected "fr-full" or "fr-legal".'
            )
        if self.slack_delta < 0.0:
            raise ValueError(
                f"SGLANG_BEAM_FLASHSPEC_SLACK_DELTA must be >= 0.0, got {self.slack_delta}"
            )
        if self.max_concurrency < 1:
            raise ValueError(
                f"SGLANG_BEAM_FLASHSPEC_MAX_CONCURRENCY must be >= 1, got {self.max_concurrency}"
            )

    @classmethod
    def from_envs(cls) -> FlashSpecConfig:
        return cls(
            enabled=envs.SGLANG_ENABLE_BEAM_FLASHSPEC.get(),
            draft_mode=envs.SGLANG_BEAM_FLASHSPEC_DRAFT_MODE.get(),
            draft_ckpt=envs.SGLANG_BEAM_FLASHSPEC_DRAFT_CKPT.get(),
            slack_delta=envs.SGLANG_BEAM_FLASHSPEC_SLACK_DELTA.get(),
            strict_1pass=envs.SGLANG_BEAM_FLASHSPEC_STRICT_1PASS.get(),
            max_concurrency=envs.SGLANG_BEAM_FLASHSPEC_MAX_CONCURRENCY.get(),
            scoring_mode=envs.SGLANG_BEAM_FLASHSPEC_SCORING_MODE.get(),
            use_cuda_graph=envs.SGLANG_BEAM_FLASHSPEC_USE_CUDA_GRAPH.get(),
        )


@dataclass(frozen=True)
class TreeBudget:
    """Allocated [D1 | D2] node counts and CUDA-graph padded bucket size."""

    n1: int
    n2_cap: int
    bucket_m: int


def select_tree_budget(
    *,
    beam_width: int,
    num_return: int,
    available_roots: int,
    is_fp8: bool = False,
) -> TreeBudget:
    """Select cliff-free [D1 | D2] node budget tuned for modern Tensor Cores.

    Use the same 192/256 buckets for BF16 weights with BF16 or FP8 KV.
    A KV-only dtype change does not switch the model's GEMMs to W8A8.
    """
    b = min(beam_width, available_roots)
    if b <= 64:
        bucket_m = 192
        n1 = b
    elif b <= 100:
        bucket_m = 256
        n1 = min(b, 96)
    else:
        bucket_m = 256
        n1 = min(b, max(96, num_return))
    n1 = max(1, min(n1, available_roots, bucket_m - 1))
    n2_cap = max(1, bucket_m - n1)
    return TreeBudget(n1=n1, n2_cap=n2_cap, bucket_m=bucket_m)


@dataclass
class FlashSpecStats:
    """Per-coordinator speculative beam telemetry (no module-level globals)."""

    graph_replays: int = 0
    eagle_drafts: int = 0
    spec_requests: int = 0
    fallback_requests: int = 0
    one_pass_hits: int = 0
    d1_repair_passes: int = 0
    d2_repair_passes: int = 0
    total_draft_nodes: int = 0
    total_repair_nodes: int = 0

    def as_dict(self) -> dict[str, int | float]:
        rate = (
            self.one_pass_hits / self.spec_requests if self.spec_requests > 0 else 0.0
        )
        return {
            "graph_replays": self.graph_replays,
            "eagle_drafts": self.eagle_drafts,
            "spec_requests": self.spec_requests,
            "fallback_requests": self.fallback_requests,
            "one_pass_hits": self.one_pass_hits,
            "one_pass_rate": rate,
            "d1_repair_passes": self.d1_repair_passes,
            "d2_repair_passes": self.d2_repair_passes,
            "total_draft_nodes": self.total_draft_nodes,
            "total_repair_nodes": self.total_repair_nodes,
        }
