#!/usr/bin/env python3
"""Benchmark OneRec beam latency and optionally export ordered SID/score pairs."""
import argparse
import asyncio
import gzip
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

os.environ.setdefault("SGLANG_ENABLE_BEAM_SHARED_CONTEXT_ATTENTION", "true")
os.environ.setdefault("SGLANG_BEAM_SHARED_CONTEXT_KERNEL", "variable_width_stream_k")
os.environ.setdefault("SGLANG_ENABLE_BEAM_DECODE_GRAPH", "true")
os.environ.setdefault("SGLANG_ENABLE_BEAM_TRIE_SELECTION_GRAPH", "true")

import sglang as sgl

MODEL_PATH = "/work/onerec/model"
REQ_PATH = "/work/onerec/requests.jsonl.gz"
LEGAL_PATH = "/work/onerec/legal.npy"
TOKEN_START = 151669
CODEBOOK_SIZE = 8192
BEGIN_TOK = 176245

# Keep existing result IDs stable for scripts that read saved benchmarks.
MODE_IDS = {
    "off": "off",
    "mode_a_trispec": "mode_a_trispec",
    "legal_set_beam": "mode_b_only",
    "legal_set_trispec": "mode_b_trispec",
    "mode_b_only": "mode_b_only",
    "mode_b_trispec": "mode_b_trispec",
}
MODE_LABELS = {
    "off": "Beam Search (full vocabulary)",
    "mode_a_trispec": "TriSpec-BB (full vocabulary)",
    "mode_b_only": "Beam Search (legal-set normalization)",
    "mode_b_trispec": "TriSpec-BB (legal-set normalization)",
}

GRAPH_BS = [
    32, 64, 128, 200, 256, 384, 500, 640, 800, 1000,
    1152, 1280, 1536, 2000, 4000,
]


def load_onerec(n_warmup: int, n_meas: int):
    legal = np.load(LEGAL_PATH)
    legal_set = set(legal.tolist())
    reqs = []
    need = n_warmup + n_meas
    with gzip.open(REQ_PATH, "rt") as f:
        for idx, line in enumerate(f):
            obj = json.loads(line)
            ids = obj["input_ids"]
            if not ids or ids[-1] != BEGIN_TOK:
                ids = ids + [BEGIN_TOK]
            reqs.append((idx, ids, obj["gt"]))
            if len(reqs) >= need:
                break
    return reqs[:n_warmup], reqs[n_warmup : n_warmup + n_meas], legal_set


def pack_sid(toks: List[int]) -> int:
    if len(toks) != 3:
        return -1
    c0 = toks[0] - TOKEN_START
    c1 = toks[1] - (TOKEN_START + CODEBOOK_SIZE)
    c2 = toks[2] - (TOKEN_START + 2 * CODEBOOK_SIZE)
    if not (0 <= c0 < CODEBOOK_SIZE and 0 <= c1 < CODEBOOK_SIZE and 0 <= c2 < CODEBOOK_SIZE):
        return -1
    return (c0 * CODEBOOK_SIZE + c1) * CODEBOOK_SIZE + c2


def compute_ndcg(sids: List[int], gt_set: set, k: int) -> float:
    if not gt_set:
        return 0.0
    dcg = 0.0
    for rank, sid in enumerate(sids[:k]):
        if sid in gt_set:
            dcg += 1.0 / math.log2(rank + 2.0)
    ideal_hits = min(len(gt_set), k)
    idcg = sum(1.0 / math.log2(r + 2.0) for r in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def build_engine(mode: str, deterministic: bool = False):
    mode = MODE_IDS.get(mode, mode)
    kwargs = dict(
        model_path=MODEL_PATH,
        dtype="bfloat16",
        mem_fraction_static=0.55,
        max_running_requests=4200,
        cuda_graph_max_bs_decode=4000,
        cuda_graph_bs_decode=GRAPH_BS,
        log_level="warning",
    )
    if deterministic:
        kwargs["enable_deterministic_inference"] = True
        kwargs["attention_backend"] = "flashinfer"
    if mode == "off":
        kwargs["enable_beam_trispec"] = False
        kwargs["beam_trispec_legal_renorm"] = False
    elif mode == "mode_a_trispec":
        kwargs["enable_beam_trispec"] = True
        kwargs["beam_trispec_legal_renorm"] = False
    elif mode == "mode_b_only":
        kwargs["enable_beam_trispec"] = False
        kwargs["beam_trispec_legal_renorm"] = True
    elif mode == "mode_b_trispec":
        kwargs["enable_beam_trispec"] = True
        kwargs["beam_trispec_legal_renorm"] = True
        kwargs["beam_trispec_max_wave_width"] = 2048
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return sgl.Engine(**kwargs)


async def eval_config(
    engine,
    reqs: List[Tuple[int, List[int], List[int]]],
    legal_set: set,
    beam_width: int,
    conc: int,
    save_preds: bool = False,
    num_return: int | None = None,
):
    num_return = beam_width if num_return is None else num_return
    sem = asyncio.Semaphore(conc)
    latencies = [0.0] * len(reqs)
    invalid = 0
    dups = 0
    len_mismatch = 0
    ks_all = [10, 32, 100, 200, 500, 1000, 2000]
    ks = sorted({k for k in ks_all if k <= num_return} | {num_return})
    recalls = {k: [] for k in ks}
    hits = {k: [] for k in ks}
    ndcgs = {k: [] for k in ks}
    preds_map: Dict[int, List[Tuple[int, float]]] = {}

    async def run_one(pos: int, req_idx: int, ids: List[int], gt_list: List[int]):
        nonlocal invalid, dups, len_mismatch
        gt_set = set(gt_list)
        async with sem:
            t0 = time.perf_counter()
            out = await engine.async_generate(
                input_ids=ids,
                sampling_params={
                    "beam_width": beam_width,
                    "n": num_return,
                    "max_new_tokens": 3,
                    "ignore_eos": True,
                },
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            latencies[pos] = dt_ms
            beam_results = out["meta_info"]["beam_results"]
            if len(beam_results) != num_return:
                len_mismatch += 1
            sids = []
            scored = []
            for item in beam_results:
                sid = pack_sid(item["output_ids"])
                if sid < 0 or sid not in legal_set:
                    invalid += 1
                sids.append(sid)
                if save_preds:
                    meta = item.get("meta_info", {})
                    sc = float(meta["sequence_score"])
                    if not math.isfinite(sc):
                        raise ValueError(f"Non-finite sequence score for request {req_idx}: {sc}")
                    scored.append((sid, sc))
            dups += len(sids) - len(set(sids))
            if gt_set:
                denom = float(len(gt_set))
                for k in ks:
                    top_k = sids[:k]
                    inter = len(set(top_k) & gt_set)
                    recalls[k].append(inter / denom)
                    hits[k].append(1.0 if inter > 0 else 0.0)
                    ndcgs[k].append(compute_ndcg(sids, gt_set, k))
            if save_preds:
                preds_map[req_idx] = scored

    t_wall0 = time.perf_counter()
    await asyncio.gather(
        *(run_one(i, ridx, ids, gt) for i, (ridx, ids, gt) in enumerate(reqs))
    )
    wall_s = time.perf_counter() - t_wall0
    arr = np.array(latencies, dtype=np.float64)
    summary = {
        "beam_width": beam_width,
        "n": num_return,
        "conc": conc,
        "num_reqs": len(reqs),
        "wall_s": round(wall_s, 4),
        "qps": round(len(reqs) / wall_s, 3),
        "mean_ms": round(float(arr.mean()), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "invalid_sids": invalid,
        "duplicate_sids": dups,
        "len_mismatch": len_mismatch,
        "recall": {str(k): round(float(np.mean(recalls[k])), 6) for k in ks},
        "hit": {str(k): round(float(np.mean(hits[k])), 6) for k in ks},
        "ndcg": {str(k): round(float(np.mean(ndcgs[k])), 6) for k in ks},
    }
    return summary, preds_map


async def run_benchmark(args):
    warmup_reqs, meas_reqs, legal_set = load_onerec(args.warmup, args.num_reqs)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = build_engine(args.mode, deterministic=args.deterministic)
    mode_label = MODE_LABELS[args.mode]
    def return_count(beam_width):
        return beam_width if args.num_return is None else args.num_return
    results = []
    saved_preds = {}
    try:
        # Warmup all beam widths used in matrix.
        widths = sorted({b for b, _ in args.matrix})
        for b in widths:
            await eval_config(
                engine, warmup_reqs[:10], legal_set, b, 1, num_return=return_count(b)
            )
        # Warm up each concurrent shape before its measurements.
        for b, c in args.matrix:
            if c > 1:
                await eval_config(
                    engine, warmup_reqs[:c], legal_set, b, c, num_return=return_count(b)
                )
        await engine.tokenizer_manager.freeze_gc()

        for b, c in args.matrix:
            do_save = args.save_preds or (args.save_preds_c1 and c == 1)
            res, pmap = await eval_config(
                engine, meas_reqs, legal_set, b, c,
                save_preds=do_save, num_return=return_count(b),
            )
            res["mode"] = args.mode
            results.append(res)
            if do_save:
                key = f"B{b}_n{res['n']}_c{c}" if args.save_preds else str(b)
                saved_preds[key] = pmap
            r_b = res["recall"][str(res["n"])]
            r_32 = res["recall"].get("32", 0.0)
            n_10 = res["ndcg"].get("10", 0.0)
            print(
                f"[{mode_label}] B={b:4d} n={res['n']:4d} C={c} | "
                f"QPS={res['qps']:6.2f} mean={res['mean_ms']:6.2f}ms "
                f"p50={res['p50_ms']:6.2f}ms p95={res['p95_ms']:6.2f}ms p99={res['p99_ms']:6.2f}ms | "
                f"R@B={r_b:.4f} R@32={r_32:.4f} N@10={n_10:.4f} "
                f"inv={res['invalid_sids']} dup={res['duplicate_sids']}",
                flush=True,
            )
    finally:
        engine.shutdown()

    out_path = out_dir / f"summary_neqb_{args.mode}.json"
    with open(out_path, "w") as f:
        json.dump(
            {
                "mode": args.mode,
                "mode_label": mode_label,
                "deterministic": args.deterministic,
                "num_reqs": args.num_reqs,
                "warmup": args.warmup,
                "window_start": args.warmup,
                "results": results,
            },
            f,
            indent=2,
        )
    print(f"Wrote {out_path}", flush=True)

    if saved_preds:
        pred_path = out_dir / f"preds_neqb_{args.mode}.json.gz"
        with gzip.open(pred_path, "wt") as f:
            json.dump(saved_preds, f)
        print(f"Wrote {pred_path}", flush=True)


def parse_matrix(spec: str) -> List[Tuple[int, int]]:
    out = []
    for item in spec.split(","):
        b_s, c_s = item.strip().split(":")
        out.append((int(b_s), int(c_s)))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--mode",
        choices=MODE_IDS,
        help="Use legal_set_beam or legal_set_trispec for legal-set normalization.",
        required=True,
    )
    p.add_argument("--num-reqs", type=int, default=200)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument(
        "--matrix",
        type=str,
        default="200:1,500:1,1000:1,2000:1,200:4,500:4,1000:4,2000:4,500:8,1000:8",
    )
    p.add_argument("--out-dir", type=str, default="/work/bench_mode_b_neqb")
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--save-preds-c1", action="store_true")
    p.add_argument("--save-preds", action="store_true", help="Save scores at every matrix point.")
    p.add_argument("--num-return", type=int, help="Override n for each beam width in the matrix.")
    args = p.parse_args()
    args.mode = MODE_IDS[args.mode]
    args.matrix = parse_matrix(args.matrix)
    if args.num_return is not None and not 1 <= args.num_return <= min(b for b, _ in args.matrix):
        p.error("--num-return must be positive and no greater than any beam width")
    if args.mode == "mode_a_trispec" and (
        args.num_return is None or args.num_return >= min(b for b, _ in args.matrix)
    ):
        p.error("mode_a_trispec requires --num-return smaller than each beam width")
    asyncio.run(run_benchmark(args))


if __name__ == "__main__":
    main()
