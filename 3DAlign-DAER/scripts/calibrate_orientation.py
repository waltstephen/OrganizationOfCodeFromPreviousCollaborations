"""Select the voxel->xyz axis convention for the frozen Uni3D-g encoder.

Text2Shape voxels follow ShapeNet's axis convention, while Uni3D does not document the frame its
point encoder was trained in, so the mapping between the two is determined empirically: we score
the 8 candidate conventions (up axis y or z, up sign, front sign) on the first 400 *validation*
shapes with frozen Uni3D-g (zero-shot chair/table accuracy + text->shape RR@1 among those shapes)
and write the winner to data/orientation.json, which every later stage reads.  The test split is
never used.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
from multiprocessing import Pool

import numpy as np
import torch

from daer.encoders import EvaTextEncoder, Uni3DPointEncoder
from daer.metrics import retrieval_metrics
from daer.text2shape import load_split, nrrd_path, shape_categories, shape_seed, voxels_to_points


def _points(args):
    root, mid, orientation = args
    return voxels_to_points(nrrd_path(root, mid), 10000, orientation, shape_seed(mid))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/text2shape")
    ap.add_argument("--n_shapes", type=int, default=400)
    ap.add_argument("--out", default="data/orientation.json")
    a = ap.parse_args()
    dev = torch.device("cuda")
    captions, _, shape_ids, cap2shape = load_split(a.root, "val")
    shape_ids = shape_ids[: a.n_shapes]
    keep = cap2shape < a.n_shapes
    caps = [c for c, k in zip(captions, keep) if k]
    cap_lab = torch.from_numpy(cap2shape[keep])
    cats = shape_categories(a.root, "val")
    is_chair = torch.tensor([cats[m] == "03001627" for m in shape_ids])

    text_enc = EvaTextEncoder().half().to(dev).eval()
    txt = []
    for i in range(0, len(caps), 256):
        tok, ln = text_enc(caps[i:i + 256])
        txt.append(tok[torch.arange(len(ln)), ln - 1].float())
    txt = torch.nn.functional.normalize(torch.cat(txt), dim=-1)
    tok, ln = text_enc(["a 3D model of a chair.", "a 3D model of a table."])
    cls_txt = torch.nn.functional.normalize(tok[torch.arange(2), ln - 1].float(), dim=-1)
    del text_enc
    torch.cuda.empty_cache()

    pc_enc = Uni3DPointEncoder().half().to(dev).eval()
    results = {}
    with Pool(32) as pool:
        for orient in itertools.product(("y", "z"), (1, -1), (1, -1)):
            pts = np.stack(pool.map(_points, [(a.root, m, orient) for m in shape_ids]))
            emb = []
            for i in range(0, len(pts), 32):
                t, _ = pc_enc(torch.from_numpy(pts[i:i + 32]).half().to(dev))
                emb.append(t[:, 0].float())
            emb = torch.nn.functional.normalize(torch.cat(emb), dim=-1)
            acc = ((emb @ cls_txt.t()).argmax(1).cpu() == (~is_chair).long()).float().mean().item() * 100
            m = retrieval_metrics(txt @ emb.t(), cap_lab, torch.arange(len(shape_ids)))
            results[orient] = {"chair_table_acc": acc, "T2S_RR@1": m["RR@1"], "T2S_RR@5": m["RR@5"]}
            print(orient, results[orient], flush=True)
    best = max(results, key=lambda k: results[k]["T2S_RR@1"] + results[k]["chair_table_acc"])
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump({"best": list(best), "candidates": {str(k): v for k, v in results.items()}},
              open(a.out, "w"), indent=1)
    print("best orientation", best)


if __name__ == "__main__":
    main()
