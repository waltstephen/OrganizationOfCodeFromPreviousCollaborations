"""Query-time scorers for ERS and helpers to run ERS over a whole query set."""
from __future__ import annotations

import os
import time

import numpy as np
import torch

from daer.ers import ERS, HierarchicalIndex
from daer.features import shape_side_all, text_side_all
from daer.global_heads import GlobalHeads
from daer.haf import HAF, ShapeSide, TextSide
from daer.metrics import retrieval_metrics


class _CachedScorer:
    """Caches exact similarities of one query; `n_evals` = #distinct (query, item) model evaluations.

    Node similarity sim(q, mu_a): if `node_query` (a query vector in the index space) is given it is
    the cosine to the child's k-means centroid; otherwise it is the exact model score
    of the query against the child's medoid item.
    """

    def __init__(self, index: HierarchicalIndex, node_query: np.ndarray | None):
        self.index, self.node_query, self.cache, self.n_evals = index, node_query, {}, 0

    def _compute(self, ids: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def items(self, ids) -> np.ndarray:
        ids = np.asarray(ids)
        new = np.array([i for i in dict.fromkeys(ids.tolist()) if i not in self.cache], dtype=np.int64)
        if len(new):
            self.cache.update(zip(new.tolist(), self._compute(new).tolist()))
            self.n_evals += len(new)
        return np.array([self.cache[i] for i in ids.tolist()], dtype=np.float32)

    def nodes(self, node_ids) -> np.ndarray:
        if self.node_query is None:
            return self.items([self.index.medoid[n] for n in node_ids])
        return np.stack([self.index.centroid[n] for n in node_ids]) @ self.node_query


class HAFText2ShapeScorer(_CachedScorer):
    """Query = one caption, gallery = shapes, item similarity = HAF pair score."""

    def __init__(self, model: HAF, ts: TextSide, ss: ShapeSide, index: HierarchicalIndex,
                 node_query: np.ndarray | None = None, bias=None):
        super().__init__(index, node_query)
        self.model, self.ts, self.ss, self.bias = model, ts, ss, bias

    @torch.no_grad()
    def _compute(self, ids):
        sub = ShapeSide(k=self.ss.k[ids], v=self.ss.v[ids])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.model.pair_scores(self.ts, sub, self.bias)[0].float().cpu().numpy()


class HAFShape2TextScorer(_CachedScorer):
    """Query = one shape, gallery = captions, item similarity = HAF pair score."""

    def __init__(self, model: HAF, ts_all: TextSide, ss: ShapeSide, index: HierarchicalIndex,
                 node_query: np.ndarray | None = None, bias=None):
        super().__init__(index, node_query)
        self.model, self.ts_all, self.ss, self.bias = model, ts_all, ss, bias

    @torch.no_grad()
    def _compute(self, ids):
        t = int(self.ts_all.mask[ids].sum(1).max())
        sub = TextSide(q=self.ts_all.q[ids, :t], mask=self.ts_all.mask[ids, :t], e3d=self.ts_all.e3d[ids])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.model.pair_scores(sub, self.ss, self.bias)[:, 0].float().cpu().numpy()


class CosineScorer(_CachedScorer):
    """Two-tower embeddings: item similarity = cosine; node similarity = cosine to the centroid."""

    def __init__(self, q: np.ndarray, gallery: np.ndarray, index: HierarchicalIndex):
        super().__init__(index, q)
        self.gallery = gallery

    def _compute(self, ids):
        return self.gallery[ids] @ self.node_query


def run_ers(ers: ERS, make_scorer, n_queries: int, n_gallery: int, k: int = 10):
    """Runs ERS for every query.  Returns (sparse Q x G score matrix with -inf outside the returned
    top-k, mean fraction of the gallery evaluated, mean ms/query)."""
    scores = torch.full((n_queries, n_gallery), -float("inf"))
    evals, t0 = 0, time.time()
    for qi in range(n_queries):
        ids, sims, n_ev = ers.search(make_scorer(qi), k)
        scores[qi, torch.from_numpy(ids)] = torch.from_numpy(sims)
        evals += n_ev
    return scores, evals / n_queries / n_gallery, (time.time() - t0) * 1000 / n_queries


def load_run(run_dir: str, dev: torch.device):
    """Best-val checkpoint of a training run -> (model, final DAP bias or None, checkpoint dict)."""
    ck = torch.load(os.path.join(run_dir, "best.pt"), map_location="cpu", weights_only=False)
    model = (GlobalHeads() if ck["args"]["arch"] == "global" else HAF()).to(dev).eval()
    model.load_state_dict(ck["model"])
    bias = None if ck["dap_bias"] is None else ck["dap_bias"].to(dev)
    return model, bias, ck


@torch.no_grad()
def ers_eval(model: HAF, feats, cfg_t2s, cfg_s2t, lambdas, space="model", mode="centroid", seed=0,
             max_queries: int | None = None):
    """ERS in both directions.  space: vectors the k-means index is built on ("model": query-independent
    vectors of the trained HAF — uniform-attention shape embedding / caption-side embedding; "uni3d":
    frozen Uni3D-g CLS/EOT embeddings).  mode: node similarity = cosine of the query's vector in the same
    space to the centroid ("centroid") or the HAF score to the child's medoid item ("medoid").
    max_queries: evaluate only the first n queries per direction (full gallery; for quick sweeps)."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        ss = shape_side_all(model, feats.shape_tokens)
        ts = text_side_all(model, feats)
        if space == "model":
            shape_vec = model.uniform_attention_shape_embedding(ss).float().cpu().numpy()
            text_vec = ts.e3d.float().cpu().numpy()
        else:
            shape_vec = feats.uni3d_shape().cpu().numpy()
            text_vec = feats.uni3d_text().cpu().numpy()
    lens = feats.text_len.cpu()
    n_caps, n_shapes = len(lens), len(feats.shape_ids)
    out = {}
    # text -> shape
    b, l, it = cfg_t2s
    idx = HierarchicalIndex(shape_vec, branching=b, levels=l, seed=seed)
    ers = ERS(idx, lambdas=lambdas, max_iters=it)

    def t2s_scorer(qi):
        t = int(lens[qi])
        q = TextSide(q=ts.q[qi:qi + 1, :t], mask=ts.mask[qi:qi + 1, :t], e3d=ts.e3d[qi:qi + 1])
        return HAFText2ShapeScorer(model, q, ss, idx, text_vec[qi] if mode == "centroid" else None)

    nq = min(max_queries or n_caps, n_caps)
    sc, frac, ms = run_ers(ers, t2s_scorer, nq, n_shapes)
    m = retrieval_metrics(sc, feats.caption_shape[:nq], torch.arange(n_shapes))
    out.update({f"T2S_{k}": v for k, v in m.items() if k != "MRR"})
    out.update({"T2S_gallery_fraction_scored": frac * 100, "T2S_ms_per_query": ms, "T2S_index_leaves": idx.n_leaves})
    # shape -> text
    b, l, it = cfg_s2t
    idx = HierarchicalIndex(text_vec, branching=b, levels=l, seed=seed)
    ers = ERS(idx, lambdas=lambdas, max_iters=it)

    def s2t_scorer(qj):
        return HAFShape2TextScorer(model, ts, ShapeSide(k=ss.k[qj:qj + 1], v=ss.v[qj:qj + 1]), idx,
                                   shape_vec[qj] if mode == "centroid" else None)

    nq = min(max_queries or n_shapes, n_shapes)
    sc, frac, ms = run_ers(ers, s2t_scorer, nq, n_caps)
    m = retrieval_metrics(sc, torch.arange(nq), feats.caption_shape)
    out.update({f"S2T_{k}": v for k, v in m.items() if k != "MRR"})
    out.update({"S2T_gallery_fraction_scored": frac * 100, "S2T_ms_per_query": ms, "S2T_index_leaves": idx.n_leaves})
    out["ers_config"] = {"space": space, "mode": mode, "t2s": cfg_t2s, "s2t": cfg_s2t, "lambdas": lambdas,
                         "n_queries_t2s": int(min(max_queries or n_caps, n_caps)),
                         "n_queries_s2t": int(min(max_queries or n_shapes, n_shapes))}
    return out

