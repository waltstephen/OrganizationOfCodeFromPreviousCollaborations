"""Efficient Retrieval Strategy (ERS).

Index: multi-level k-means tree over the gallery; internal nodes keep their centroid, leaves
keep item ids.

Search (per query): repeated root-to-leaf descents.  At an internal node s every child a is scored

    UCT_Lite(s,a) = l1 * sim(q, mu_a) + l2 * N_success(s,a) / (N(s,a)+eps) + l3 * sqrt(ln N(s) / (N(s,a)+eps))

and the arg-max child is followed (exhausted subtrees are skipped).  Reaching a leaf scores its items
with the model similarity and adds them to the candidate set C; if any of them enters the current
top-K of C, N_success is incremented along the path (the unsupervised stand-in for "past retrieval
successes" — ground truth is never available at inference).  After I_max descents (or when the
tree is exhausted) C is sorted and the top-K returned.  ln N(s) is taken as 0 while N(s) = 0, so
the first descent is greedy on similarity; afterwards the exploration term (eps = 1e-6) makes the
search visit not-yet-tried children in decreasing similarity order before re-visiting branches.

`sim(q, mu_a)` is supplied by a scorer: cosine to the centroid for two-tower embeddings, or —
for the pair-wise HAF model, whose embeddings only exist for (query, item) pairs — the HAF score
of the query against the child's medoid item (gallery item closest to the centroid).
"""
from __future__ import annotations

import math

import faiss
import numpy as np


class HierarchicalIndex:
    def __init__(self, vectors: np.ndarray, branching: int, levels: int, seed: int = 0):
        self.vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        self.branching, self.levels, self.seed = branching, levels, seed
        self.children: list[list[int]] = []
        self.items: list[np.ndarray | None] = []
        self.centroid: list[np.ndarray] = []
        self.medoid: list[int] = []
        self._build(np.arange(len(vectors)), depth=0)
        self.n_leaves = sum(it is not None for it in self.items)

    def _new(self, items: np.ndarray, centroid: np.ndarray) -> int:
        nid = len(self.children)
        self.children.append([])
        self.items.append(None)
        c = centroid / max(np.linalg.norm(centroid), 1e-12)
        self.centroid.append(c)
        self.medoid.append(int(items[np.argmax(self.vectors[items] @ c)]))
        return nid

    def _build(self, items: np.ndarray, depth: int, nid: int | None = None) -> int:
        if nid is None:
            nid = self._new(items, self.vectors[items].mean(0))
        if depth == self.levels or len(items) <= self.branching:
            self.items[nid] = items
            return nid
        km = faiss.Kmeans(self.vectors.shape[1], self.branching, niter=25, spherical=True,
                          seed=self.seed + nid, min_points_per_centroid=1, max_points_per_centroid=100000)
        km.train(self.vectors[items])
        _, assign = km.index.search(self.vectors[items], 1)
        for c in range(self.branching):
            sub = items[assign[:, 0] == c]
            if len(sub):
                child = self._new(sub, km.centroids[c])
                self.children[nid].append(child)
                self._build(sub, depth + 1, child)
        return nid


class ERS:
    def __init__(self, index: HierarchicalIndex, lambdas=(0.6, 0.2, 0.2), eps: float = 1e-6, max_iters: int = 32):
        self.index, self.eps, self.max_iters = index, eps, max_iters
        self.l1, self.l2, self.l3 = lambdas

    def search(self, scorer, k: int) -> tuple[np.ndarray, np.ndarray, int]:
        """scorer.items(ids)->sims, scorer.nodes(node_ids)->sims.  Returns (top ids, scores, #model evals)."""
        idx = self.index
        n_visit: dict[int, int] = {}
        n_sa: dict[tuple[int, int], int] = {}
        n_succ: dict[tuple[int, int], int] = {}
        exhausted: set[int] = set()
        node_sim: dict[int, float] = {}
        cand_ids, cand_scores = [], []
        for _ in range(self.max_iters):
            if 0 in exhausted:
                break
            s, path = 0, []
            while idx.items[s] is None:
                kids = [c for c in idx.children[s] if c not in exhausted]
                new = [c for c in kids if c not in node_sim]
                if new:
                    node_sim.update(zip(new, scorer.nodes(new).tolist()))
                ln = math.log(n_visit[s]) if n_visit.get(s, 0) > 0 else 0.0
                best, best_u = None, -float("inf")
                for c in kids:
                    nsa = n_sa.get((s, c), 0)
                    u = (self.l1 * node_sim[c] + self.l2 * n_succ.get((s, c), 0) / (nsa + self.eps)
                         + self.l3 * math.sqrt(ln / (nsa + self.eps)))
                    if u > best_u:
                        best, best_u = c, u
                n_visit[s] = n_visit.get(s, 0) + 1
                n_sa[(s, best)] = n_sa.get((s, best), 0) + 1
                path.append((s, best))
                s = best
            leaf_items = idx.items[s]
            sims = scorer.items(leaf_items)
            prev_kth = np.partition(np.concatenate(cand_scores), -k)[-k] if sum(map(len, cand_scores)) >= k else -np.inf
            cand_ids.append(leaf_items)
            cand_scores.append(sims)
            if (sims > prev_kth).any():
                for edge in path:
                    n_succ[edge] = n_succ.get(edge, 0) + 1
            # mark the leaf (and every fully explored ancestor) as exhausted
            exhausted.add(s)
            for parent, _child in reversed(path):
                if all(c in exhausted for c in idx.children[parent]):
                    exhausted.add(parent)
                else:
                    break
        ids, scores = np.concatenate(cand_ids), np.concatenate(cand_scores)
        top = np.argsort(-scores)[:k]
        return ids[top], scores[top], scorer.n_evals
