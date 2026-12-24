"""Text2Shape test evaluation: S2T / T2S RR@1, RR@5, NDCG@5 (+ RR@10, MRR).

Rows:
  * Uni3D-g zero-shot (exact KNN on the frozen global embeddings) — the reference baseline;
  * trained runs (best val checkpoint): exhaustive scoring over the whole gallery, and — for HAF
    runs — the Efficient Retrieval Strategy (ERS) over a k-means index of the gallery.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch

from daer.features import load_features, score_matrix
from daer.haf import HAF
from daer.metrics import text2shape_table
from daer.retrieval import ers_eval, load_run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat_dir", default="features/text2shape")
    ap.add_argument("--split", default="test")
    ap.add_argument("--runs", nargs="*", default=[], help="name=run_dir pairs")
    ap.add_argument("--ers_t2s", default="12,2,24", help="branching,levels,max_iters for the shape index")
    ap.add_argument("--ers_s2t", default="20,2,24", help="branching,levels,max_iters for the caption index")
    ap.add_argument("--lambdas", default="0.6,0.2,0.2")
    ap.add_argument("--ers_space", choices=["model", "uni3d"], default="model")
    ap.add_argument("--ers_mode", choices=["centroid", "medoid"], default="centroid")
    ap.add_argument("--ers_max_queries", type=int, default=None, help="ERS on the first n queries only (smoke tests)")
    ap.add_argument("--ers_runs", nargs="*", default=None, help="run names to evaluate with ERS (default: all HAF runs)")
    ap.add_argument("--out", default="results/text2shape_test.json")
    a = ap.parse_args()
    dev = torch.device("cuda")
    feats = load_features(a.feat_dir, a.split, dev)
    results = {}
    t0 = time.time()
    results["Uni3D-g zero-shot + KNN"] = text2shape_table((feats.uni3d_text() @ feats.uni3d_shape().t()).cpu(),
                                                          feats.caption_shape)
    results["Uni3D-g zero-shot + KNN"]["exhaustive_s"] = time.time() - t0
    print("Uni3D-g", results["Uni3D-g zero-shot + KNN"], flush=True)
    cfg_t2s = tuple(int(x) for x in a.ers_t2s.split(","))
    cfg_s2t = tuple(int(x) for x in a.ers_s2t.split(","))
    lambdas = tuple(float(x) for x in a.lambdas.split(","))
    for spec in a.runs:
        name, run_dir = spec.split("=")
        model, bias, ck = load_run(run_dir, dev)
        t0 = time.time()
        res = text2shape_table(score_matrix(model, feats), feats.caption_shape)
        res["exhaustive_s"] = time.time() - t0
        res["best_val_step"] = ck["step"]
        results[f"{name} (exhaustive)"] = res
        print(name, "exhaustive", res, flush=True)
        if bias is not None:
            results[f"{name} (exhaustive, final DAP bias at inference)"] = text2shape_table(
                score_matrix(model, feats, bias), feats.caption_shape)
            print(name, "with bias", results[f"{name} (exhaustive, final DAP bias at inference)"], flush=True)
        if isinstance(model, HAF) and (a.ers_runs is None or name in a.ers_runs):
            results[f"{name} + ERS"] = ers_eval(model, feats, cfg_t2s, cfg_s2t, lambdas, a.ers_space, a.ers_mode,
                                                max_queries=a.ers_max_queries)
            print(name, "ERS", results[f"{name} + ERS"], flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(results, open(a.out, "w"), indent=1)
    cols = ["S2T_RR@1", "S2T_RR@5", "S2T_NDCG@5", "T2S_RR@1", "T2S_RR@5", "T2S_NDCG@5"]
    print("| Method | " + " | ".join(cols) + " |")
    for k, v in results.items():
        print(f"| {k} | " + " | ".join(f"{v[c]:.2f}" for c in cols) + " |")


if __name__ == "__main__":
    main()
