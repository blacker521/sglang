# Copyright 2026 SGLang Team
# SPDX-License-Identifier: Apache-2.0
"""Paired live Engine benchmark. Run each mode in a clean process, then compare.

Set FLASHSPEC_DATA to a folder with model/ and requests.jsonl.gz. For eagle_attn,
set SGLANG_BEAM_FLASHSPEC_DRAFT_CKPT. Modes share the same prompts and settings.
"""

import argparse
import gzip
import hashlib
import json
import math
import os
import statistics
import time
from itertools import islice, pairwise
from pathlib import Path


def generate(engine, prompts, width):
    return engine.generate(
        input_ids=prompts,
        sampling_params={
            "beam_width": width,
            "n": 32,
            "max_new_tokens": 3,
            "temperature": 0.0,
            "ignore_eos": True,
        },
    )


def items(result):
    rows = result["meta_info"]["beam_results"]
    pairs = [(r["output_ids"], float(r["meta_info"]["sequence_score"])) for r in rows]
    assert len(pairs) == len({tuple(t) for t, _ in pairs}) == 32
    assert all(len(t) == 3 and math.isfinite(s) for t, s in pairs)
    assert all(a[1] >= b[1] for a, b in pairwise(pairs))
    return pairs


def counters(engine):
    return engine.get_server_info()["internal_states"][0].get("beam_flashspec", {})


def run(args):
    spec = args.mode != "stock"
    root = Path(os.environ["FLASHSPEC_DATA"])
    if args.mode == "eagle_attn":
        assert Path(os.environ["SGLANG_BEAM_FLASHSPEC_DRAFT_CKPT"]).is_file()
    os.environ.update(
        SGLANG_ENABLE_BEAM_SHARED_CONTEXT_ATTENTION="1",
        SGLANG_BEAM_SHARED_CONTEXT_KERNEL=args.kernel,
        SGLANG_ENABLE_BEAM_TRIE_SELECTION_GRAPH="1",
        SGLANG_ENABLE_BEAM_DECODE_GRAPH="1",
        SGLANG_ENABLE_BEAM_FLASHSPEC=str(int(spec)),
        SGLANG_BEAM_FLASHSPEC_DRAFT_MODE=args.mode if spec else "level0",
        SGLANG_BEAM_FLASHSPEC_MAX_CONCURRENCY="2",
        SGLANG_BEAM_FLASHSPEC_SLACK_DELTA="0",
        SGLANG_BEAM_FLASHSPEC_STRICT_1PASS="0",
        SGLANG_BEAM_FLASHSPEC_SCORING_MODE="fr-full",
        SGLANG_BEAM_FLASHSPEC_USE_CUDA_GRAPH="1",
    )
    from importlib.metadata import version

    import sglang as sgl
    import torch

    # Match the SID training boundary. Raw prompts are only a negative control.
    begin = json.loads((root / "metadata.json").read_text())["begin"]
    with gzip.open(root / "requests.jsonl.gz", "rt") as f:
        prompts = [
            json.loads(line)["input_ids"] for line in islice(f, 2304, 2306 + args.count)
        ]
    assert len(prompts) == args.count + 2 and args.count >= 4
    if not args.raw_prompts:
        prompts = [p if p[-1] == begin else [*p, begin] for p in prompts]
    info = {
        "begin": None if args.raw_prompts else begin,
        "kernel": version("sglang-kernel"),
        "skip_version_check": os.getenv("SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK", "0"),
        "prompt_sha256": hashlib.sha256(json.dumps(prompts).encode()).hexdigest(),
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "flashinfer": version("flashinfer-python"),
        "source": sgl.__file__,
        "kv": args.kv,
    }
    if args.kernel != "variable_width_stream_k":
        info["beam_kernel"] = args.kernel
    if args.deterministic:
        info["deterministic"] = True
    print(info, flush=True)
    out = {"info": info, "mode": args.mode, "results": {}}
    engine = sgl.Engine(
        model_path=str(root / "model"),
        dtype="bfloat16",
        kv_cache_dtype=args.kv,
        attention_backend="flashinfer",
        enable_deterministic_inference=args.deterministic,
        mem_fraction_static=0.50,
        context_length=4096,
        chunked_prefill_size=-1,
        max_running_requests=2048,
        page_size=1,
        disable_radix_cache=True,
        cuda_graph_bs_decode=[
            1,
            32,
            50,
            64,
            100,
            128,
            192,
            256,
            384,
            500,
            512,
            1000,
            1024,
        ],
        log_level="warning",
    )
    try:
        for width in [50, 100, 256, 500, 1000, 64]:
            batch = width == 64
            requests = [prompts[2:6]] if batch else prompts[2:]
            for p in prompts[:2]:
                generate(engine, p, width)
            before = counters(engine)
            ms, outputs = [], []
            for p in requests:
                start = time.perf_counter_ns()
                response = generate(engine, p, width)
                ms.append((time.perf_counter_ns() - start) / 1e6)
                outputs.extend(items(o) for o in (response if batch else [response]))
            after = counters(engine)
            diff = {k: v - before[k] for k, v in after.items() if k != "one_pass_rate"}
            print(
                args.mode,
                args.kv,
                width,
                round(statistics.mean(ms), 3),
                diff,
                flush=True,
            )
            if not spec:
                assert not after
            elif batch:
                assert diff["fallback_requests"] == 4 and diff["spec_requests"] == 0, (
                    diff
                )
            else:
                assert (
                    diff["spec_requests"] == len(requests)
                    and diff["fallback_requests"] == 0
                ), diff
                assert diff["graph_replays"] >= len(requests), diff
                assert diff["eagle_drafts"] == (
                    len(requests) if args.mode == "eagle_attn" else 0
                ), diff
            out["results"][str(width)] = {"ms": ms, "outputs": outputs, "route": diff}
            args.output.write_text(json.dumps(out))
    finally:
        engine.shutdown()


def compare(args):
    ref, cand = [json.loads(p.read_text()) for p in (args.reference, args.output)]
    assert (
        ref["mode"] == "stock"
        and cand["mode"] != "stock"
        and ref["info"] == cand["info"]
    )
    assert (
        ref["results"].keys()
        == cand["results"].keys()
        == {"50", "100", "256", "500", "1000", "64"}
    )
    passed = True
    for width, a in ref["results"].items():
        b = cand["results"][width]
        overlaps, errors, first = [], [], []
        for x, y in zip(a["outputs"], b["outputs"], strict=True):
            left, right = [{tuple(t): s for t, s in row} for row in (x, y)]
            shared = left.keys() & right.keys()
            overlaps.append(len(shared) / 32)
            errors.extend(abs(left[t] - right[t]) for t in shared)
            first.append(x[0][0] == y[0][0])
        score = lambda r: statistics.mean(s for row in r["outputs"] for _, s in row)
        delta = abs(score(a) - score(b))
        ov = statistics.mean(overlaps)
        err = max(errors, default=math.inf)
        ok = (
            (a["outputs"] == b["outputs"])
            if width == "64"
            else (ov >= 0.99 and err < 0.15 and delta < 0.02)
        )
        passed &= ok
        ma, mb = map(statistics.mean, (a["ms"], b["ms"]))
        print(
            f"B={width} stock={ma:.3f} spec={mb:.3f} ratio={ma / mb:.3f} overlap={ov:.4%} top1={sum(first)}/{len(first)} max_diff={err:.5f} mean_drift={delta:.5f} pass={ok}"
        )
    if not passed:
        raise SystemExit("Strict parity failed; timing is diagnostic only.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["stock", "level0", "eagle_attn", "compare"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--kv", choices=["bfloat16", "fp8_e4m3"], default="bfloat16")
    parser.add_argument(
        "--raw-prompts", action="store_true", help="Reproduce the no-begin control"
    )
    parser.add_argument(
        "--kernel",
        choices=["variable_width_stream_k", "variable_width"],
        default="variable_width_stream_k",
    )
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--count", type=int, default=32)
    args = parser.parse_args()
    if args.mode == "compare":
        compare(args)
    else:
        run(args)
