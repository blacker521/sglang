#!/usr/bin/env python3
"""Compare full-vocabulary and legal-set beam search with TriSpec-BB on L20."""
import argparse
import gzip
import json
import math
from pathlib import Path
import numpy as np


def compare_det_exactness(det_only_path: Path, det_trispec_path: Path):
    with gzip.open(det_only_path, "rt") as f:
        ref = json.load(f)
    with gzip.open(det_trispec_path, "rt") as f:
        cand = json.load(f)

    out = {}
    for b_str in sorted(ref.keys(), key=int):
        r_map = ref[b_str]
        c_map = cand[b_str]
        set_overlaps = []
        exact_order = 0
        max_score_diff = 0.0
        n_reqs = len(r_map)
        for rid, r_list in r_map.items():
            c_list = c_map[rid]
            r_sids = [x[0] for x in r_list]
            c_sids = [x[0] for x in c_list]
            inter = len(set(r_sids) & set(c_sids))
            set_overlaps.append(inter / max(len(r_sids), 1))
            if r_sids == c_sids:
                exact_order += 1
            r_sc = dict(r_list)
            for sid, sc in c_list:
                if sid in r_sc:
                    max_score_diff = max(max_score_diff, abs(sc - r_sc[sid]))
        out[b_str] = {
            "num_reqs": n_reqs,
            "mean_set_overlap": round(float(np.mean(set_overlaps)), 6),
            "min_set_overlap": round(float(np.min(set_overlaps)), 6),
            "exact_order_rate": round(exact_order / max(n_reqs, 1), 6),
            "max_score_diff": float(max_score_diff),
        }
    return out


def compare_predictions(ref_path: Path, candidate_path: Path):
    with gzip.open(ref_path, "rt") as f:
        reference = json.load(f)
    with gzip.open(candidate_path, "rt") as f:
        candidate = json.load(f)
    if not reference or reference.keys() != candidate.keys():
        raise ValueError("Reference and candidate must cover the same nonempty matrix")

    report = {}
    for point, ref_reqs in reference.items():
        cand_reqs = candidate[point]
        if not ref_reqs or ref_reqs.keys() != cand_reqs.keys():
            raise ValueError(f"Reference and candidate request IDs differ at {point}")
        requests = {}
        for request_id, expected in ref_reqs.items():
            actual = cand_reqs[request_id]
            ref_scores = dict(expected)
            cand_scores = dict(actual)
            ref_ids = [sid for sid, _ in expected]
            cand_ids = [sid for sid, _ in actual]
            if len(ref_scores) != len(ref_ids) or len(cand_scores) != len(cand_ids):
                raise ValueError(f"Duplicate SID at {point}, request {request_id}")
            if any(not math.isfinite(score) for score in (*ref_scores.values(), *cand_scores.values())):
                raise ValueError(f"Non-finite score at {point}, request {request_id}")
            same_set = ref_scores.keys() == cand_scores.keys()
            same_order = ref_ids == cand_ids
            shared = ref_scores.keys() & cand_scores.keys()
            score_diff = max(
                (abs(ref_scores[sid] - cand_scores[sid]) for sid in shared),
                default=None,
            )
            requests[request_id] = {
                "same_set": same_set,
                "same_order": same_order,
                "same_scores": same_set and ref_scores == cand_scores,
                "shared_sids": len(shared),
                "max_shared_sid_score_diff": score_diff,
            }
        report[point] = {
            "requests": len(requests),
            "same_set": sum(r["same_set"] for r in requests.values()),
            "same_order": sum(r["same_order"] for r in requests.values()),
            "same_scores": sum(r["same_scores"] for r in requests.values()),
            "exact_order_and_scores": sum(
                r["same_order"] and r["same_scores"] for r in requests.values()
            ),
            "max_shared_sid_score_diff": max(
                (r["max_shared_sid_score_diff"] for r in requests.values()
                 if r["max_shared_sid_score_diff"] is not None),
                default=None,
            ),
            "per_request": requests,
        }
    return report


def compare_mode_a_vs_b_preds(off_preds_path: Path, modeb_preds_path: Path, trie_path: str):
    from safetensors import safe_open

    with safe_open(trie_path, framework="pt", device="cpu") as data:
        a_keys = data.get_tensor("root_token_ids").numpy().astype(np.int64)
        b_keys = data.get_tensor("level1_token_ids").numpy().astype(np.int64)
        a_off = data.get_tensor("level1_offsets").numpy().astype(np.int64)
        c_off = data.get_tensor("level2_offsets").numpy().astype(np.int64)
    d1_deg = np.diff(a_off)
    d2_deg = np.diff(c_off)
    a_for_b = np.repeat(a_keys, d1_deg)
    ab_keys = a_for_b * 8192 + b_keys
    unary_pairs = set(ab_keys[d2_deg == 1].tolist())

    with gzip.open(off_preds_path, "rt") as f:
        off_p = json.load(f)
    with gzip.open(modeb_preds_path, "rt") as f:
        mb_p = json.load(f)

    out = {}
    for b_str in sorted(off_p.keys(), key=int):
        b = int(b_str)
        o_map = off_p[b_str]
        m_map = mb_p[b_str]
        ov_b = []
        ov_32 = []
        ov_10 = []
        unary_frac_off_b = []
        unary_frac_mb_b = []
        unary_frac_off_32 = []
        unary_frac_mb_32 = []
        for rid, o_list in o_map.items():
            m_list = m_map[rid]
            o_sids = [x[0] for x in o_list]
            m_sids = [x[0] for x in m_list]
            ov_b.append(len(set(o_sids) & set(m_sids)) / b)
            ov_32.append(len(set(o_sids[:32]) & set(m_sids[:32])) / min(32, b))
            ov_10.append(len(set(o_sids[:10]) & set(m_sids[:10])) / min(10, b))
            # pair key = sid // 8192
            unary_frac_off_b.append(sum((s // 8192) in unary_pairs for s in o_sids) / b)
            unary_frac_mb_b.append(sum((s // 8192) in unary_pairs for s in m_sids) / b)
            unary_frac_off_32.append(sum((s // 8192) in unary_pairs for s in o_sids[:32]) / 32.0)
            unary_frac_mb_32.append(sum((s // 8192) in unary_pairs for s in m_sids[:32]) / 32.0)
        out[b_str] = {
            "set_overlap_at_B": round(float(np.mean(ov_b)), 4),
            "set_overlap_at_32": round(float(np.mean(ov_32)), 4),
            "set_overlap_at_10": round(float(np.mean(ov_10)), 4),
            "unary_frac_mode_a_topB": round(float(np.mean(unary_frac_off_b)), 4),
            "unary_frac_mode_b_topB": round(float(np.mean(unary_frac_mb_b)), 4),
            "unary_frac_mode_a_top32": round(float(np.mean(unary_frac_off_32)), 4),
            "unary_frac_mode_b_top32": round(float(np.mean(unary_frac_mb_32)), 4),
        }
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-dir", type=str, default="/work/bench_mode_b_neqb")
    p.add_argument("--trie-path", type=str, default="/work/onerec/model/trie_output_head.safetensors")
    p.add_argument("--compare", nargs=2, type=Path, metavar=("REF", "CAND"))
    p.add_argument("--out", type=Path, help="Write the per-request comparison JSON.")
    args = p.parse_args()
    if args.compare:
        report = compare_predictions(*args.compare)
        if args.out:
            args.out.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({
            point: {k: v for k, v in summary.items() if k != "per_request"}
            for point, summary in report.items()
        }, indent=2))
        return
    base = Path(args.base_dir)

    report = {}
    det_only = base / "det_only" / "preds_neqb_mode_b_only.json.gz"
    det_tri = base / "det_trispec" / "preds_neqb_mode_b_trispec.json.gz"
    if det_only.exists() and det_tri.exists():
        report["mode_b_deterministic_exactness"] = compare_det_exactness(det_only, det_tri)

    off_p = base / "preds_neqb_off.json.gz"
    mb_p = base / "preds_neqb_mode_b_trispec.json.gz"
    if off_p.exists() and mb_p.exists():
        report["mode_a_vs_mode_b_structure"] = compare_mode_a_vs_b_preds(
            off_p, mb_p, args.trie_path
        )
        # Compute exact iso-latency recall checkpoints on full-vocabulary and legal-set decoding (B=2000).
        gt_map = {}
        with gzip.open("/work/onerec/requests.jsonl.gz", "rt") as f:
            for idx, line in enumerate(f):
                if idx >= 220:
                    break
                if idx >= 20:
                    gt_map[str(idx)] = set(json.loads(line)["gt"])
        with gzip.open(off_p, "rt") as f:
            off_all = json.load(f)
        with gzip.open(mb_p, "rt") as f:
            mb_all = json.load(f)
        iso_ks = [200, 400, 500, 750, 800, 1000, 1200, 1400, 1450, 1500, 1600, 1800, 2000]
        iso_curve = {"mode_a_from_B2000": {}, "mode_b_from_B2000": {}}
        for name, src in (("mode_a_from_B2000", off_all["2000"]), ("mode_b_from_B2000", mb_all["2000"])):
            for k in iso_ks:
                recs = []
                for rid, lst in src.items():
                    gt = gt_map.get(rid, set())
                    if gt:
                        sids = {x[0] for x in lst[:k]}
                        recs.append(len(sids & gt) / len(gt))
                iso_curve[name][str(k)] = round(float(np.mean(recs)), 6)
        report["iso_latency_recall_curve"] = iso_curve

    for mode in ("off", "mode_b_only", "mode_b_trispec"):
        sp = base / f"summary_neqb_{mode}.json"
        if sp.exists():
            with open(sp) as f:
                report[f"summary_{mode}"] = json.load(f)

    out_path = base / "combined_mode_b_neqb_report.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
