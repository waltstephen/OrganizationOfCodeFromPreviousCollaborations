"""Hierarchical Attention Fusion (HAF) module.

For a caption i (token features F_text, T_i x 1024) and a shape j (token features F_3D, N x 1024,
N = 513 Uni3D-g tokens) the module computes

    Q = F_text W_Q,  K = F_3D W_K^3D,  V_3D = F_3D W_V^3D,  V_text = F_text W_V^text
    A = softmax_rows(Q K^T / sqrt(d) + b)                     (+ DAP bias b, see dap.py)
    Z_text = A V_3D,   Z_3D = A^T V_text
    E_text = g_text(Pool(Z_text)),  E_3D = g_3D(Pool(Z_3D)),  Pool = mean
    s_ij = <E_text/|E_text|, E_3D/|E_3D|>

Because the embeddings of a pair depend on *both* inputs, s_ij is evaluated for every
(caption, shape) pair: the InfoNCE matrix of a batch is the B x B matrix of HAF pair scores and
retrieval ranks a gallery by HAF pair scores (exhaustive, or pruned by ERS).

Two exact algebraic identities make pair scoring cheap (no approximation):
  * Pool(Z_text) = mean_t A[t] V_3D = (mean_t A[t]) V_3D, so only the T-averaged attention row
    (length N) is multiplied with V_3D;
  * every row of A sums to one, hence Pool(Z_3D) = (1/N) sum_n sum_t A[t,n] V_text[t]
    = (1/N) sum_t V_text[t]: with mean pooling, E_3D is a caption-side quantity (computed once per
    caption and cached in TextSide), while the shape enters the pair score through E_text, computed
    from the gallery's cached per-shape K/V — so scoring a query against a whole gallery reuses one
    caption-side pass plus the cached shape K/V.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


def mlp(d_in: int, d_out: int) -> nn.Sequential:
    """g_text / g_3D: 2-layer MLP with GELU (768 -> 768)."""
    return nn.Sequential(nn.Linear(d_in, d_out), nn.GELU(), nn.Linear(d_out, d_out))


@dataclass
class TextSide:
    q: torch.Tensor      # B x T x d   queries
    mask: torch.Tensor   # B x T       valid-token mask
    e3d: torch.Tensor    # B x d'      normalised E_3D = g_3D(Pool(Z_3D)) (caption-side, see docstring)


@dataclass
class ShapeSide:
    k: torch.Tensor      # S x N x d
    v: torch.Tensor      # S x N x d


class HAF(nn.Module):
    def __init__(self, in_dim: int = 1024, d: int = 768, d_out: int = 768, n_points: int = 513,
                 init_temperature: float = 0.07):
        super().__init__()
        self.d, self.n_points = d, n_points
        self.w_q = nn.Linear(in_dim, d, bias=False)
        self.w_k3d = nn.Linear(in_dim, d, bias=False)
        self.w_v3d = nn.Linear(in_dim, d, bias=False)
        self.w_vtext = nn.Linear(in_dim, d, bias=False)
        self.g_text = mlp(d, d_out)
        self.g_3d = mlp(d, d_out)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / init_temperature)))

    def text_side(self, f_text: torch.Tensor, lengths: torch.Tensor) -> TextSide:
        t = f_text.shape[1]
        mask = torch.arange(t, device=f_text.device)[None, :] < lengths[:, None]
        v_text = self.w_vtext(f_text) * mask[..., None]
        pooled_z3d = v_text.sum(1) / self.n_points  # = mean_n (A^T V_text)[n]  (exact, rows of A sum to 1)
        return TextSide(q=self.w_q(f_text), mask=mask, e3d=F.normalize(self.g_3d(pooled_z3d), dim=-1))

    def shape_side(self, f_3d: torch.Tensor) -> ShapeSide:
        return ShapeSide(k=self.w_k3d(f_3d), v=self.w_v3d(f_3d))

    def attention_logits(self, ts: TextSide, ss: ShapeSide) -> torch.Tensor:
        """Pre-softmax token-to-point logits for all pairs: B_text x B_shape x T x N."""
        return torch.einsum("itd,jnd->ijtn", ts.q, ss.k) / math.sqrt(self.d)

    def scores_from_logits(self, logits: torch.Tensor, ts: TextSide, ss: ShapeSide,
                           bias: torch.Tensor | None = None) -> torch.Tensor:
        """HAF pair scores s_ij from (optionally DAP-modulated) logits. bias: T_max x N or None."""
        if bias is not None:
            logits = logits + bias[: logits.shape[2], : logits.shape[3]]
        attn = logits.softmax(dim=-1)                                   # A (row-wise softmax)
        m = ts.mask.to(attn.dtype)
        a_bar = torch.einsum("ijtn,it->ijn", attn, m) / m.sum(1)[:, None, None]  # mean_t A[t]
        pooled_ztext = torch.einsum("ijn,jnd->ijd", a_bar, ss.v)        # Pool(Z_text)
        e_text = F.normalize(self.g_text(pooled_ztext), dim=-1)          # E_text
        return torch.einsum("ijd,id->ij", e_text, ts.e3d.to(e_text.dtype))

    def pair_scores(self, ts: TextSide, ss: ShapeSide, bias: torch.Tensor | None = None) -> torch.Tensor:
        return self.scores_from_logits(self.attention_logits(ts, ss), ts, ss, bias)

    @staticmethod
    def exp_logits(logits: torch.Tensor) -> torch.Tensor:
        """exp(L - rowmax(L)) in fp16, cached once per MCTS search (see `scores_from_exp`)."""
        return (logits.float() - logits.amax(-1, keepdim=True).float()).exp().half()

    @torch.no_grad()
    def scores_from_exp(self, e: torch.Tensor, ts: TextSide, ss: ShapeSide,
                        exp_bias: torch.Tensor | None = None) -> torch.Tensor:
        """Same scores as `scores_from_logits(logits, ..., bias)` with e = exp_logits(logits) and
        exp_bias = exp(bias): softmax(L + b) = e * exp(b) / sum_n(e * exp(b)).  Evaluating an MCTS state
        then costs one re-weighting of the cached e instead of a new softmax over B x B x T x N logits."""
        t, n = e.shape[2], e.shape[3]
        if exp_bias is not None:
            e = e * exp_bias[:t, :n].to(e.dtype)
        z = e.sum(-1, dtype=torch.float32)                                 # softmax denominators (i,j,t)
        m = ts.mask[:, :t].float()
        w = m[:, None, :] / (z * m.sum(1)[:, None, None])                  # mean_t weights / denominators
        a_bar = torch.einsum("ijtn,ijt->ijn", e, w.to(e.dtype)).float()    # mean_t A[t]
        pooled_ztext = torch.einsum("ijn,jnd->ijd", a_bar, ss.v.float())   # Pool(Z_text)
        e_text = F.normalize(self.g_text(pooled_ztext), dim=-1)
        return torch.einsum("ijd,id->ij", e_text, ts.e3d.float())

    def uniform_attention_shape_embedding(self, ss: ShapeSide) -> torch.Tensor:
        """Query-independent shape vector (E_text with uniform attention) used to build the ERS index."""
        return F.normalize(self.g_text(ss.v.mean(1)), dim=-1)


def bidirectional_infonce(scores: torch.Tensor, logit_scale: torch.Tensor) -> torch.Tensor:
    """Bidirectional InfoNCE: L_t2v + L_v2t on the B x B score matrix (diagonal = positives)."""
    logits = scores.float() * logit_scale.exp().clamp(max=100)
    target = torch.arange(len(scores), device=scores.device)
    return F.cross_entropy(logits, target) + F.cross_entropy(logits.t(), target)
