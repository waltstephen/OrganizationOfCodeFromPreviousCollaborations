"""Build colored point clouds and cache frozen Uni3D-g token features for Text2Shape.

Outputs (per split, under --out):
  {split}_shape_tokens.npy  float16  S x 513 x 1024   (token 0 = Uni3D-g CLS shape embedding)
  {split}_text_tokens.npy   float16  C x L x 1024     (L = longest caption of the split, <= 77)
  {split}_text_len.npy      int64    C               (#valid tokens incl. SOT/EOT; EOT = len-1)
  {split}_meta.json         captions, caption->shape index, shape ids
"""
from __future__ import annotations

import argparse
import json
import os
from multiprocessing import Pool

import numpy as np
import torch

from daer.encoders import EvaTextEncoder, Uni3DPointEncoder
from daer.text2shape import SPLITS, load_split, nrrd_path, shape_seed, voxels_to_points


def _points(args):
    root, mid, orientation = args
    return voxels_to_points(nrrd_path(root, mid), 10000, orientation, shape_seed(mid))


def extract_shapes(root, out, orientation, dev, bs=32):
    enc = Uni3DPointEncoder().half().to(dev).eval()
    for split in SPLITS:
        _, _, shape_ids, _ = load_split(root, split)
        with Pool(64) as pool:
            pts = np.stack(pool.map(_points, [(root, m, orientation) for m in shape_ids], chunksize=16))
        np.save(os.path.join(root, f"points_{split}.npy"), pts.astype(np.float32))
        feats = np.lib.format.open_memmap(os.path.join(out, f"{split}_shape_tokens.npy"), mode="w+",
                                          dtype=np.float16, shape=(len(shape_ids), 513, 1024))
        for i in range(0, len(pts), bs):
            tok, _ = enc(torch.from_numpy(pts[i:i + bs]).half().to(dev))
            feats[i:i + bs] = tok.cpu().numpy()
        feats.flush()
        print(f"[shapes] {split}: {feats.shape}", flush=True)


def extract_texts(root, out, dev, bs=256):
    enc = EvaTextEncoder().half().to(dev).eval()
    for split in SPLITS:
        captions, _, shape_ids, cap2shape = load_split(root, split)
        toks, lens = [], []
        for i in range(0, len(captions), bs):
            t, ln = enc(captions[i:i + bs])
            toks.append(t.cpu())
            lens.append(ln.cpu())
        lens = torch.cat(lens)
        toks = torch.cat(toks)[:, : int(lens.max())]
        np.save(os.path.join(out, f"{split}_text_tokens.npy"), toks.numpy().astype(np.float16))
        np.save(os.path.join(out, f"{split}_text_len.npy"), lens.numpy())
        json.dump({"captions": captions, "caption_shape": cap2shape.tolist(), "shape_ids": shape_ids},
                  open(os.path.join(out, f"{split}_meta.json"), "w"))
        print(f"[texts] {split}: {tuple(toks.shape)} max_len={int(lens.max())}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/text2shape")
    ap.add_argument("--out", default="features/text2shape")
    ap.add_argument("--orientation", default="data/orientation.json")
    ap.add_argument("--part", choices=["shapes", "texts"], required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda")
    if a.part == "shapes":
        extract_shapes(a.root, a.out, tuple(json.load(open(a.orientation))["best"]), dev)
    else:
        extract_texts(a.root, a.out, dev)


if __name__ == "__main__":
    main()
