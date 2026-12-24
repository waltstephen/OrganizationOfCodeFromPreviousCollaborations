"""Two-tower baseline on the same data: MLP heads over the frozen Uni3D-g global embeddings.

This is the comparison model rather than a component of the HAF pipeline: it isolates what
token-to-point attention buys by training E_text = g_text(EOT), E_3D = g_3D(CLS) with the same
bidirectional InfoNCE, optimiser, schedule and data order as the HAF runs.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from daer.haf import mlp


class GlobalHeads(nn.Module):
    def __init__(self, in_dim: int = 1024, d: int = 768, init_temperature: float = 0.07):
        super().__init__()
        self.in_text = nn.Linear(in_dim, d)
        self.in_3d = nn.Linear(in_dim, d)
        self.g_text = mlp(d, d)
        self.g_3d = mlp(d, d)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / init_temperature)))

    def embed_text(self, eot: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.g_text(self.in_text(eot)), dim=-1)

    def embed_shape(self, cls: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.g_3d(self.in_3d(cls)), dim=-1)
