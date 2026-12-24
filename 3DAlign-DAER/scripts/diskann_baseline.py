"""Uni3D-g + DiskANN row of the larger-gallery text->3D table.

Runs in the separate Python 3.11 venv `.venv-diskann` (diskannpy 0.7 ships no cp312 wheels).
Inputs are the L2-normalised Uni3D-g query/gallery embeddings and targets written by
scripts/eval_large_gallery.py; the result row is merged into its JSON output.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time

import diskannpy
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb_dir", default="features/large_gallery")
    ap.add_argument("--results", default="results/large_gallery_t2s.json")
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    q = np.load(os.path.join(a.emb_dir, "uni3d_queries.npy")).astype(np.float32)
    g = np.load(os.path.join(a.emb_dir, "uni3d_gallery.npy")).astype(np.float32)
    target = np.load(os.path.join(a.emb_dir, "targets.npy"))
    index_dir = os.path.join(a.emb_dir, "diskann_index")
    shutil.rmtree(index_dir, ignore_errors=True)
    os.makedirs(index_dir)
    t0 = time.time()
    diskannpy.build_disk_index(g, "mips", index_dir, complexity=128, graph_degree=64,
                               search_memory_maximum=1.0, build_memory_maximum=16.0, num_threads=a.threads,
                               vector_dtype=np.float32)
    build = time.time() - t0
    index = diskannpy.StaticDiskIndex(index_dir, num_threads=a.threads, num_nodes_to_cache=10000,
                                      distance_metric="mips", vector_dtype=np.float32, dimensions=g.shape[1])
    t0 = time.time()
    ids = index.batch_search(q, k_neighbors=10, complexity=64, num_threads=a.threads, beam_width=2).identifiers
    ms = (time.time() - t0) * 1000 / len(q)
    row = {f"R@{k}": float((ids[:, :k] == target[:, None]).any(1).mean() * 100) for k in (1, 5, 10)}
    row.update({"ms_per_query": ms, "build_s": build})
    print("Uni3D-g + DiskANN (R=64, L_build=128, L_search=64)", row)
    res = json.load(open(a.results))
    res["rows"]["Uni3D-g + DiskANN (R=64, L_build=128, L_search=64)"] = row
    json.dump(res, open(a.results, "w"), indent=1)


if __name__ == "__main__":
    main()
