"""Retrieval metrics of the Text2Shape protocol (RR@k, NDCG@k, MRR).

Implements the Text2Shape / TriCoLo retrieval metrics on a dense score matrix:
binary relevance (same shape id), RR@k = fraction of queries with >=1 relevant item in the top-k,
NDCG@k with ideal DCG built from min(#relevant, k) relevant items.  For text->shape every query
has one relevant shape; for shape->text the relevant set is all captions of the shape (~5), which
is why S2T NDCG@5 is lower than S2T RR@1 under the standard Text2Shape evaluation protocol.
"""
from __future__ import annotations

import torch


@torch.no_grad()
def retrieval_metrics(scores: torch.Tensor, query_labels: torch.Tensor, gallery_labels: torch.Tensor,
                      ks=(1, 5, 10), ndcg_k: int = 5) -> dict[str, float]:
    """scores: Q x G (higher = more similar). Labels are integer shape ids."""
    scores = scores.float()
    query_labels, gallery_labels = query_labels.to(scores.device), gallery_labels.to(scores.device)
    kmax = max(max(ks), ndcg_k)
    top = scores.topk(kmax, dim=1).indices
    rel = (gallery_labels[top] == query_labels[:, None]).float()  # Q x kmax
    out = {f"RR@{k}": rel[:, :k].amax(1).mean().item() * 100 for k in ks}
    n_rel = torch.bincount(gallery_labels)[query_labels].float()  # relevant items per query
    disc = 1.0 / torch.log2(torch.arange(2, ndcg_k + 2, device=scores.device).float())
    dcg = (rel[:, :ndcg_k] * disc).sum(1)
    ideal_mask = torch.arange(ndcg_k, device=scores.device)[None, :] < n_rel.clamp(max=ndcg_k)[:, None]
    idcg = (ideal_mask.float() * disc).sum(1)
    out[f"NDCG@{ndcg_k}"] = (dcg / idcg).mean().item() * 100
    # rank of the first relevant item (MRR)
    best_rel = torch.where(gallery_labels[None, :] == query_labels[:, None], scores,
                           torch.full_like(scores, -float("inf"))).amax(1)
    rank = (scores > best_rel[:, None]).sum(1) + 1
    out["MRR"] = (1.0 / rank.float()).mean().item() * 100
    return out


def text2shape_table(t2s_scores: torch.Tensor, caption_shape: torch.Tensor) -> dict[str, float]:
    """t2s_scores: (#captions x #shapes).  Returns S2T and T2S metrics under the standard
    Text2Shape evaluation protocol."""
    n_shapes = t2s_scores.shape[1]
    shape_labels = torch.arange(n_shapes)
    t2s = retrieval_metrics(t2s_scores, caption_shape, shape_labels)
    s2t = retrieval_metrics(t2s_scores.t(), shape_labels, caption_shape)
    return {**{f"T2S_{k}": v for k, v in t2s.items()}, **{f"S2T_{k}": v for k, v in s2t.items()}}
