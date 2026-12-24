"""Text2Shape (Chen et al., 2018) ShapeNet chairs/tables: official splits + colored point clouds.

Captions come from the official pre-processed split pickles (`processed_captions_{split}.p`,
decoded with the official `shapenet.json` vocabulary) so the train/val/test caption sets match
the standard protocol used by Text2Shape / TriCoLo / Parts2Words (test: 7,452 captions, 1,492
shapes).  Shapes come from the official colored 128^3 surface voxelisations
(`nrrd_256_filter_div_128`): every occupied surface voxel is a colored surface sample, so we
draw 10,000 of them (jittered inside the voxel) to obtain the xyz+rgb point clouds that the
Uni3D-g encoder expects.
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle

import nrrd
import numpy as np

SPLITS = ("train", "val", "test")


def load_split(root: str, split: str):
    """Returns (captions, caption_model_ids, shape_ids, caption_to_shape_index)."""
    vocab = json.load(open(os.path.join(root, "text2shape-data/shapenet/shapenet.json")))["idx_to_word"]
    d = pickle.load(open(os.path.join(root, f"text2shape-data/shapenet/processed_captions_{split}.p"), "rb"),
                    encoding="latin1")
    captions, mids = [], []
    for word_ids, _category, model_id in d["caption_tuples"]:
        captions.append(" ".join(vocab[str(int(w))] for w in word_ids if w != 0))
        mids.append(model_id)
    shape_ids = list(dict.fromkeys(mids))  # unique, order of first appearance
    index = {m: i for i, m in enumerate(shape_ids)}
    return captions, mids, shape_ids, np.array([index[m] for m in mids], dtype=np.int64)


def shape_categories(root: str, split: str) -> dict[str, str]:
    d = pickle.load(open(os.path.join(root, f"text2shape-data/shapenet/processed_captions_{split}.p"), "rb"),
                    encoding="latin1")
    return {t[2]: t[1] for t in d["caption_tuples"]}


# Voxel axis 0 is the vertical axis, axis 1 front/back, axis 2 left/right (symmetric).
# `orientation` = (up_axis_name, up_sign, front_sign); calibrated on the val split
# (scripts/calibrate_orientation.py) against the frozen Uni3D-g model.
def voxels_to_points(path: str, n_points: int, orientation: tuple[str, int, int], seed: int) -> np.ndarray:
    vox, _ = nrrd.read(path)  # (4, 128, 128, 128) uint8 RGBA
    occ = np.argwhere(vox[3] > 0)
    rgb = vox[:3, occ[:, 0], occ[:, 1], occ[:, 2]].T.astype(np.float32) / 255.0
    rng = np.random.default_rng(seed)
    sel = rng.choice(len(occ), n_points, replace=len(occ) < n_points)
    p = occ[sel].astype(np.float32) + rng.uniform(-0.5, 0.5, size=(n_points, 3)).astype(np.float32)
    up_axis, up_sign, front_sign = orientation
    up, front, side = up_sign * p[:, 0], front_sign * p[:, 1], p[:, 2]
    xyz = np.stack([side, up, front], 1) if up_axis == "y" else np.stack([side, front, up], 1)
    xyz -= xyz.mean(0)
    xyz /= np.linalg.norm(xyz, axis=1).max()
    return np.concatenate([xyz, rgb[sel]], 1)


def shape_seed(model_id: str) -> int:
    return int(hashlib.md5(model_id.encode()).hexdigest()[:8], 16)


def nrrd_path(root: str, model_id: str) -> str:
    return os.path.join(root, "nrrd_256_filter_div_128", model_id, f"{model_id}.nrrd")
