"""Choose the ERS configuration on the *validation* split.

Index space x node-similarity mode are compared at I_max = 24 descents (selected by S2T + T2S RR@1);
I_max in {12, 48} is then swept for the selected configuration to show the cost/recall trade-off.
Writes results/ers_val_sweep.json; evaluate.py / eval_large_gallery.py take the selected options.
"""
from __future__ import annotations

import argparse
import json
import os

import torch

from daer.features import load_features
from daer.retrieval import ers_eval, load_run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat_dir", default="features/text2shape")
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default="results/ers_val_sweep.json")
    ap.add_argument("--max_queries", type=int, default=None, help="first n val queries per direction")
    a = ap.parse_args()
    dev = torch.device("cuda")
    feats = load_features(a.feat_dir, "val", dev)
    model, _, _ = load_run(a.run, dev)
    lambdas = (0.6, 0.2, 0.2)
    sweep = []

    def run(space, mode, iters):
        r = ers_eval(model, feats, (12, 2, iters), (20, 2, iters), lambdas, space, mode, max_queries=a.max_queries)
        r["score"] = r["T2S_RR@1"] + r["S2T_RR@1"]
        sweep.append(r)
        print(json.dumps(r), flush=True)
        return r

    for space in ("model", "uni3d"):
        for mode in ("centroid", "medoid"):
            run(space, mode, 24)
    best = max(sweep, key=lambda r: r["score"])
    for iters in (12, 48):
        run(best["ers_config"]["space"], best["ers_config"]["mode"], iters)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(sweep, open(a.out, "w"), indent=1)
    json.dump(best["ers_config"], open(os.path.join(os.path.dirname(a.out), "ers_selected.json"), "w"))
    print("selected (I_max=24):", best["ers_config"])


if __name__ == "__main__":
    main()
