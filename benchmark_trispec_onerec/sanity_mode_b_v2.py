#!/usr/bin/env python3
"""Quick L20 check for the legal-set two-wave fast path under
strict KV leak checking (SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY=1).
"""
import asyncio
import gzip
import json
import os
import time
import numpy as np

os.environ.setdefault("SGLANG_ENABLE_BEAM_SHARED_CONTEXT_ATTENTION", "true")
os.environ.setdefault("SGLANG_BEAM_SHARED_CONTEXT_KERNEL", "variable_width_stream_k")
os.environ.setdefault("SGLANG_ENABLE_BEAM_DECODE_GRAPH", "true")
os.environ.setdefault("SGLANG_ENABLE_BEAM_TRIE_SELECTION_GRAPH", "true")
os.environ.setdefault("SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY", "1")
os.environ.setdefault("SGLANG_BEAM_TRISPEC_TRACE_REQ", "1")

import sglang as sgl

MODEL_PATH = "/work/onerec/model"
REQ_PATH = "/work/onerec/requests.jsonl.gz"
LEGAL_PATH = "/work/onerec/legal.npy"
TOKEN_START = 151669
CODEBOOK_SIZE = 8192
BEGIN_TOK = 176245


def load_data(n_reqs: int):
    legal = np.load(LEGAL_PATH)
    legal_set = set(legal.tolist())
    reqs = []
    with gzip.open(REQ_PATH, "rt") as f:
        for line in f:
            obj = json.loads(line)
            ids = obj["input_ids"]
            if not ids or ids[-1] != BEGIN_TOK:
                ids = ids + [BEGIN_TOK]
            reqs.append((ids, set(obj["gt"])))
            if len(reqs) >= n_reqs:
                break
    return reqs, legal_set


def pack_sid(toks):
    if len(toks) != 3:
        return -1
    c0 = toks[0] - TOKEN_START
    c1 = toks[1] - (TOKEN_START + CODEBOOK_SIZE)
    c2 = toks[2] - (TOKEN_START + 2 * CODEBOOK_SIZE)
    if not (0 <= c0 < CODEBOOK_SIZE and 0 <= c1 < CODEBOOK_SIZE and 0 <= c2 < CODEBOOK_SIZE):
        return -1
    return (c0 * CODEBOOK_SIZE + c1) * CODEBOOK_SIZE + c2


async def run_point(engine, reqs, legal_set, beam_width: int, conc: int):
    sem = asyncio.Semaphore(conc)
    latencies = []
    invalid = 0
    dups = 0
    recalls = []

    async def one(ids, gt):
        nonlocal invalid, dups
        async with sem:
            t0 = time.perf_counter()
            out = await engine.async_generate(
                input_ids=ids,
                sampling_params={
                    "beam_width": beam_width,
                    "n": beam_width,
                    "max_new_tokens": 3,
                    "ignore_eos": True,
                },
            )
            dt = (time.perf_counter() - t0) * 1000.0
            latencies.append(dt)
            beam_results = out["meta_info"]["beam_results"]
            assert len(beam_results) == beam_width, f"Expected {beam_width}, got {len(beam_results)}"
            sids = []
            for item in beam_results:
                sid = pack_sid(item["output_ids"])
                if sid < 0 or sid not in legal_set:
                    invalid += 1
                sids.append(sid)
            dups += len(sids) - len(set(sids))
            if gt:
                recalls.append(len(set(sids) & gt) / len(gt))

    t_start = time.perf_counter()
    await asyncio.gather(*(one(ids, gt) for ids, gt in reqs))
    wall = time.perf_counter() - t_start
    arr = np.array(latencies, dtype=np.float64)
    print(
        f"[SANITY LEGAL-SET TRISPEC] B=n={beam_width:4d} C={conc} N={len(reqs):2d} "
        f"QPS={len(reqs)/wall:6.2f} mean={arr.mean():6.2f}ms "
        f"p50={np.percentile(arr, 50):6.2f}ms p99={np.percentile(arr, 99):6.2f}ms "
        f"R@B={np.mean(recalls):.4f} inv={invalid} dup={dups}",
        flush=True,
    )
    assert invalid == 0, f"Found {invalid} invalid SIDs!"
    assert dups == 0, f"Found {dups} duplicate SIDs!"


async def main():
    reqs, legal_set = load_data(24)
    warmup = reqs[:4]
    meas = reqs[4:24]

    engine = sgl.Engine(
        model_path=MODEL_PATH,
        dtype="bfloat16",
        mem_fraction_static=0.55,
        max_running_requests=4200,
        cuda_graph_max_bs_decode=4000,
        cuda_graph_bs_decode=[
            32, 64, 128, 200, 256, 384, 500, 640, 800, 1000,
            1152, 1280, 1536, 2000, 4000,
        ],
        enable_beam_trispec=True,
        beam_trispec_legal_renorm=True,
        beam_trispec_max_wave_width=2048,
        log_level="warning",
    )
    try:
        # Warmup each B, then freeze GC.
        for b in (200, 500, 1000, 2000):
            await run_point(engine, warmup, legal_set, b, 1)
        await engine.tokenizer_manager.freeze_gc()
        os.environ["SGLANG_BEAM_TRISPEC_TRACE_REQ"] = "0"
        for b in (200, 500, 1000, 2000):
            await run_point(engine, meas, legal_set, b, 1)
        for b in (200, 500, 1000, 2000):
            await run_point(engine, meas, legal_set, b, 4)
        print("SANITY_MODE_B_V2_STRICT_KV_PASSED", flush=True)
    finally:
        engine.shutdown()


if __name__ == "__main__":
    asyncio.run(main())
