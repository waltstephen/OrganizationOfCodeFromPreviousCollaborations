"""Larger-gallery text->3D retrieval.

Queries: the 7,452 Text2Shape *test* captions.  Gallery: all 14,899 Text2Shape shapes
(test + val + train; 10x the standard test gallery), so every query has 1 target among 14,898
distractors.  15k shapes is the largest gallery whose HAF key/value cache (513 x 768 x 2 bf16
values = 1.5 MB per shape) fits on one GPU.

Rows: Uni3D-g embeddings + exact KNN / FAISS-IVF / FAISS-HNSW / ERS (+ DiskANN via
scripts/diskann_baseline.py), the same-data global reference + exact KNN, and HAF models
(exhaustive HAF scoring and ERS).  Recall@K = RR@K.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import faiss
import numpy as np
import torch

from daer.ers import ERS, HierarchicalIndex
from daer.features import SplitFeatures, haf_score_matrix, load_features, shape_side_all, text_side_all
from daer.global_heads import GlobalHeads
from daer.haf import ShapeSide, TextSide
from daer.metrics import retrieval_metrics
from daer.retrieval import CosineScorer, HAFText2ShapeScorer, load_run, run_ers


def recall_from_ids(ids: np.ndarray, target: np.ndarray, ks=(1, 5, 10)) -> dict[str, float]:
    return {f"R@{k}": float((ids[:, :k] == target[:, None]).any(1).mean() * 100) for k in ks}


def faiss_rows(name, q, g, target, threads):
    faiss.omp_set_num_threads(threads)
    rows = {}
    d = g.shape[1]
    indexes = {
        "exact KNN (FAISS IndexFlatIP)": faiss.IndexFlatIP(d),
        "FAISS-IVF (nlist=256, nprobe=8)": faiss.IndexIVFFlat(faiss.IndexFlatIP(d), d, 256, faiss.METRIC_INNER_PRODUCT),
        "FAISS-HNSW (M=32, efSearch=64)": faiss.IndexHNSWFlat(d, 32, faiss.METRIC_INNER_PRODUCT),
    }
    for label, index in indexes.items():
        t0 = time.time()
        if isinstance(index, faiss.IndexIVFFlat):
            index.train(g)
            index.nprobe = 8
        if isinstance(index, faiss.IndexHNSWFlat):
            index.hnsw.efConstruction = 200
        index.add(g)
        if isinstance(index, faiss.IndexHNSWFlat):
            index.hnsw.efSearch = 64
        build = time.time() - t0
        t0 = time.time()
        _, ids = index.search(q, 10)
        rows[f"{name} + {label}"] = {**recall_from_ids(ids, target), "ms_per_query": (time.time() - t0) * 1000 / len(q),
                                     "build_s": build}
        print(f"{name} + {label}", rows[f"{name} + {label}"], flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat_dir", default="features/text2shape")
    ap.add_argument("--runs", nargs="*", default=[], help="name=run_dir (HAF or global)")
    ap.add_argument("--ers", default="25,2,24", help="branching,levels,max_iters")
    ap.add_argument("--lambdas", default="0.6,0.2,0.2")
    ap.add_argument("--ers_space", choices=["model", "uni3d"], default="model")
    ap.add_argument("--ers_mode", choices=["centroid", "medoid"], default="centroid")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--out", default="results/large_gallery_t2s.json")
    ap.add_argument("--emb_dir", default="features/large_gallery", help="Uni3D-g embeddings for diskann_baseline.py")
    ap.add_argument("--max_queries", type=int, default=None, help="first n test captions only (smoke tests)")
    ap.add_argument("--max_train_shapes", type=int, default=None, help="first n train-split distractors only (smoke tests)")
    a = ap.parse_args()
    dev = torch.device("cuda")
    test = load_features(a.feat_dir, "test", dev)
    if a.max_queries:
        n = a.max_queries
        test = SplitFeatures(test.shape_tokens, test.text_tokens[:n], test.text_len[:n], test.caption_shape[:n],
                             test.captions[:n], test.shape_ids)
    val, train = (load_features(a.feat_dir, s, torch.device("cpu")) for s in ("val", "train"))
    # test shapes first, so every caption's target keeps its test-split shape index
    gallery_tokens = torch.cat([test.shape_tokens.cpu(), val.shape_tokens, train.shape_tokens[:a.max_train_shapes]])
    n_gallery = len(gallery_tokens)
    target = test.caption_shape.numpy()
    branching, levels, iters = (int(x) for x in a.ers.split(","))
    lambdas = tuple(float(x) for x in a.lambdas.split(","))
    print(f"queries={len(target)} gallery={n_gallery}", flush=True)

    rows = {}
    q = test.uni3d_text().cpu().numpy().astype(np.float32)
    g = torch.nn.functional.normalize(gallery_tokens[:, 0].float(), dim=-1).numpy()
    os.makedirs(a.emb_dir, exist_ok=True)
    for fname, arr in (("uni3d_queries.npy", q), ("uni3d_gallery.npy", g), ("targets.npy", target)):
        np.save(os.path.join(a.emb_dir, fname), arr)
    rows.update(faiss_rows("Uni3D-g", q, g, target, a.threads))
    idx = HierarchicalIndex(g, branching, levels)
    sc, frac, ms = run_ers(ERS(idx, lambdas, max_iters=iters), lambda i: CosineScorer(q[i], g, idx), len(q), n_gallery)
    rows["Uni3D-g + ERS"] = {**{k.replace("RR", "R"): v for k, v in retrieval_metrics(
        sc, test.caption_shape, torch.arange(n_gallery)).items() if k.startswith("RR")},
        "ms_per_query": ms, "gallery_fraction_scored": frac * 100}
    print("Uni3D-g + ERS", rows["Uni3D-g + ERS"], flush=True)

    for spec in a.runs:
        name, run_dir = spec.split("=")
        model, _, _ = load_run(run_dir, dev)
        if isinstance(model, GlobalHeads):
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                qe = model.embed_text(test.eot_tokens()).float().cpu().numpy()
                ge = torch.cat([model.embed_shape(gallery_tokens[i:i + 4096, 0].to(dev)).float().cpu()
                                for i in range(0, n_gallery, 4096)]).numpy()
            rows.update({k: v for k, v in faiss_rows(name, qe, ge, target, a.threads).items() if "exact" in k})
            continue
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            ss = shape_side_all(model, gallery_tokens)
        torch.cuda.synchronize()
        t0 = time.time()
        sc = haf_score_matrix(model, test.text_tokens, test.text_len, ss)
        ms = (time.time() - t0) * 1000 / len(target)
        rows[f"{name} (exhaustive HAF scoring)"] = {
            **{k.replace("RR", "R"): v for k, v in retrieval_metrics(sc, test.caption_shape, torch.arange(n_gallery)).items()
               if k.startswith("RR")}, "ms_per_query": ms, "gallery_fraction_scored": 100.0}
        print(name, "exhaustive", rows[f"{name} (exhaustive HAF scoring)"], flush=True)
        del sc
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            ts = text_side_all(model, test)
            if a.ers_space == "model":
                shape_vec = torch.cat([model.uniform_attention_shape_embedding(ShapeSide(k=ss.k[i:i + 1024], v=ss.v[i:i + 1024]))
                                       for i in range(0, n_gallery, 1024)]).float().cpu().numpy()
                query_vec = ts.e3d.float().cpu().numpy()
            else:
                shape_vec, query_vec = g, q
        idx = HierarchicalIndex(shape_vec, branching, levels)
        lens = test.text_len.cpu()

        def scorer(qi):
            t = int(lens[qi])
            return HAFText2ShapeScorer(model, TextSide(q=ts.q[qi:qi + 1, :t], mask=ts.mask[qi:qi + 1, :t],
                                                       e3d=ts.e3d[qi:qi + 1]), ss, idx,
                                       query_vec[qi] if a.ers_mode == "centroid" else None)

        sc, frac, ms = run_ers(ERS(idx, lambdas, max_iters=iters), scorer, len(target), n_gallery)
        rows[f"{name} + ERS"] = {**{k.replace("RR", "R"): v for k, v in retrieval_metrics(
            sc, test.caption_shape, torch.arange(n_gallery)).items() if k.startswith("RR")},
            "ms_per_query": ms, "gallery_fraction_scored": frac * 100}
        print(name, "ERS", rows[f"{name} + ERS"], flush=True)
        del ss, ts
        torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump({"n_queries": len(target), "n_gallery": n_gallery, "rows": rows}, open(a.out, "w"), indent=1)
    print("| Method | R@1 | R@5 | R@10 | ms/query | % gallery scored |")
    for k, v in rows.items():
        print(f"| {k} | {v['R@1']:.2f} | {v['R@5']:.2f} | {v['R@10']:.2f} | {v['ms_per_query']:.2f} | "
              f"{v.get('gallery_fraction_scored', float('nan')):.1f} |")


if __name__ == "__main__":
    main()
