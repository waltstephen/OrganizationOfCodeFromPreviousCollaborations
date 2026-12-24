"""Cached frozen-encoder features and dense (exhaustive) scoring of a caption x shape gallery."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from daer.haf import HAF, ShapeSide, TextSide


@dataclass
class SplitFeatures:
    shape_tokens: torch.Tensor   # S x 513 x 1024 fp16
    text_tokens: torch.Tensor    # C x L x 1024 fp16
    text_len: torch.Tensor       # C
    caption_shape: torch.Tensor  # C  (index into shapes)
    captions: list[str]
    shape_ids: list[str]

    def eot_tokens(self) -> torch.Tensor:
        """Uni3D-g global text embeddings (EOT token of every caption), unnormalised."""
        return self.text_tokens[torch.arange(len(self.text_len), device=self.text_len.device), self.text_len - 1]

    def uni3d_text(self) -> torch.Tensor:
        return F.normalize(self.eot_tokens().float(), dim=-1)

    def uni3d_shape(self) -> torch.Tensor:
        """Uni3D-g global shape embeddings (CLS token), L2-normalised."""
        return F.normalize(self.shape_tokens[:, 0].float(), dim=-1)


def load_features(feat_dir: str, split: str, device: torch.device) -> SplitFeatures:
    meta = json.load(open(os.path.join(feat_dir, f"{split}_meta.json")))
    return SplitFeatures(
        shape_tokens=torch.from_numpy(np.load(os.path.join(feat_dir, f"{split}_shape_tokens.npy"))).to(device),
        text_tokens=torch.from_numpy(np.load(os.path.join(feat_dir, f"{split}_text_tokens.npy"))).to(device),
        text_len=torch.from_numpy(np.load(os.path.join(feat_dir, f"{split}_text_len.npy"))).to(device),
        caption_shape=torch.tensor(meta["caption_shape"]),
        captions=meta["captions"], shape_ids=meta["shape_ids"])


@torch.no_grad()
def shape_side_all(model: HAF, shape_tokens: torch.Tensor, chunk: int = 256) -> ShapeSide:
    """K, V for a gallery; `shape_tokens` may live on the CPU (chunks are moved to the model device).
    Outputs are preallocated so a 15k-shape gallery needs 1x (not 2x) its 23 GB K/V cache."""
    dev = model.w_k3d.weight.device
    first = model.shape_side(shape_tokens[:1].to(dev))
    shape = (len(shape_tokens),) + tuple(first.k.shape[1:])
    k = torch.empty(shape, dtype=first.k.dtype, device=dev)
    v = torch.empty(shape, dtype=first.v.dtype, device=dev)
    for i in range(0, len(shape_tokens), chunk):
        part = model.shape_side(shape_tokens[i:i + chunk].to(dev))
        k[i:i + chunk], v[i:i + chunk] = part.k, part.v
    return ShapeSide(k=k, v=v)


@torch.no_grad()
def text_side_all(model: HAF, feats: SplitFeatures, chunk: int = 512) -> TextSide:
    parts = [model.text_side(feats.text_tokens[i:i + chunk], feats.text_len[i:i + chunk])
             for i in range(0, len(feats.text_len), chunk)]
    return TextSide(q=torch.cat([p.q for p in parts]), mask=torch.cat([p.mask for p in parts]),
                    e3d=torch.cat([p.e3d for p in parts]))


@torch.no_grad()
def haf_score_matrix(model: HAF, text_tokens: torch.Tensor, text_len: torch.Tensor, ss: ShapeSide,
                     bias: torch.Tensor | None = None, max_elems: float = 6e8, shape_chunk: int = 2048) -> torch.Tensor:
    """Exhaustive HAF pair scores for every (caption, shape) pair: C x S (float32, on CPU).
    The gallery is processed in blocks of `shape_chunk` shapes (bounds einsum temporaries for 15k galleries)."""
    n_total = ss.k.shape[0]
    order = torch.argsort(text_len).tolist()
    lens = text_len.cpu()
    out = torch.empty(len(order), n_total)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for s0 in range(0, n_total, shape_chunk):
            block = ShapeSide(k=ss.k[s0:s0 + shape_chunk], v=ss.v[s0:s0 + shape_chunk])
            n_shapes, n_points = block.k.shape[:2]
            i = 0
            while i < len(order):
                # chunk by (sorted) length so the B x S x T x N attention block stays within max_elems
                n = max(1, int(max_elems // (n_shapes * n_points * int(lens[order[i]]))))
                n = max(1, int(max_elems // (n_shapes * n_points * int(lens[order[min(i + n, len(order)) - 1]]))))
                idx = order[i:i + n]
                t = int(lens[idx].max())
                ts = model.text_side(text_tokens[idx, :t], text_len[idx])
                out[idx, s0:s0 + n_shapes] = model.pair_scores(ts, block, bias).float().cpu()
                i += n
    return out


@torch.no_grad()
def score_matrix(model, feats: SplitFeatures, bias: torch.Tensor | None = None) -> torch.Tensor:
    """C x S caption-shape scores for a trained HAF model or the GlobalHeads reference."""
    if isinstance(model, HAF):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ss = shape_side_all(model, feats.shape_tokens)
        return haf_score_matrix(model, feats.text_tokens, feats.text_len, ss, bias)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        eot = feats.eot_tokens()
        return (model.embed_text(eot) @ model.embed_shape(feats.shape_tokens[:, 0]).t()).float().cpu()
