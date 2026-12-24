"""Models: the CCG framework and the RoBERTa baseline.

CCG prediction for label l_i made by player P_k:

    logit_i^(k)(x) = W_i^T h_k(x) + b_i + sum_{j != i} m_ij^(k) * Psi_ij * w_ij * h_ij(h_k(x))

  * h_k            : causal feature encoder of player k, R^768 -> R^d, on the RoBERTa <s> vector
  * W_i^T h + b_i  : label classification weights of the weighted-CE loss L_base
  * h_ij           : Neural SEM, a 2-layer MLP (hidden 256, ReLU) per (child i, parent j) pair;
                     parameters are shared/factorised as h_ij(f) = r_i^T ReLU(W1 f + b1 + c_j)
  * w_ij           : learnable causal strength l_j -> l_i, Psi_ij = eta^{I_rare(i,j)}
  * m^(k)          : causal mask of player k; the diagonal (self-loops) is always excluded.
The final prediction for label i is the one of the player that owns i.
"""
import copy

import torch
import torch.nn as nn
from transformers import AutoModel


class TextEncoder(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.roberta = AutoModel.from_pretrained(name, add_pooling_layer=False)
        self.dim = self.roberta.config.hidden_size

    def embed(self, input_ids):
        return self.roberta.embeddings.word_embeddings(input_ids)

    def forward(self, attention_mask, input_ids=None, inputs_embeds=None):
        out = self.roberta(input_ids=input_ids, inputs_embeds=inputs_embeds, attention_mask=attention_mask)
        return out.last_hidden_state[:, 0]


class RobertaClassifier(nn.Module):
    """Standard RoBERTa fine-tuning baseline (RobertaForSequenceClassification head, sigmoid outputs)."""

    def __init__(self, name, num_labels, dropout=0.1):
        super().__init__()
        self.encoder = TextEncoder(name)
        d = self.encoder.dim
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, d), nn.Tanh(), nn.Dropout(dropout),
                                  nn.Linear(d, num_labels))

    def forward(self, input_ids, attention_mask):
        return self.head(self.encoder(attention_mask, input_ids=input_ids))


class PlayerEncoder(nn.Module):
    """Causal feature encoder h_k of player P_k."""

    def __init__(self, d_in, d, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_in, d), nn.GELU(), nn.LayerNorm(d))

    def forward(self, x):
        return self.net(x)


class NeuralSEM(nn.Module):
    """h_ij(f; theta_ij) = r_i^T ReLU(W1 f + b1 + c_j): returns (..., L_child, L_parent)."""

    def __init__(self, d, num_labels, hidden=256):
        super().__init__()
        self.inp = nn.Linear(d, hidden)
        self.parent = nn.Parameter(torch.randn(num_labels, hidden) * 0.02)
        self.child = nn.Parameter(torch.randn(num_labels, hidden) * hidden ** -0.5)

    def forward(self, f):
        z = torch.relu(self.inp(f).unsqueeze(-2) + self.parent)
        return torch.einsum("...jk,ik->...ij", z, self.child)


class CCGModel(nn.Module):
    def __init__(self, name, num_labels, n_players, w_init, psi, d=768, sem_hidden=256, use_sem=True):
        super().__init__()
        L = num_labels
        self.L = L
        self.encoder = TextEncoder(name)
        self.players = nn.ModuleList([PlayerEncoder(self.encoder.dim, d) for _ in range(n_players)])
        self.classifier = nn.Linear(d, L)
        self.use_sem = use_sem
        if use_sem:
            self.sem = NeuralSEM(d, L, sem_hidden)
            self.w = nn.Parameter(torch.as_tensor(w_init, dtype=torch.float32))
            self.register_buffer("psi", torch.as_tensor(psi, dtype=torch.float32))
        # before the causal graph exists (warm-up) a single player sees every pair j != i
        self.register_buffer("masks", (1.0 - torch.eye(L)).unsqueeze(0))
        self.register_buffer("owner", torch.zeros(L, dtype=torch.long))
        self.n_active = 1

    def effective_w(self):
        """Psi(eta) * w : causal strengths with rare-label edge enhancement."""
        return self.psi * self.w

    def activate_players(self, owner, masks):
        """Install the causal partition; players 1..N-1 start as copies of the warm-up player."""
        n = masks.shape[0]
        for k in range(1, n):
            self.players[k].load_state_dict(copy.deepcopy(self.players[0].state_dict()))
        self.owner = torch.as_tensor(owner, dtype=torch.long, device=self.owner.device)
        self.masks = masks.to(self.owner.device)
        self.n_active = n

    def player_logits(self, x):
        feats = torch.stack([p(x) for p in self.players[: self.n_active]])  # (N, B, d)
        logits = self.classifier(feats)  # (N, B, L)
        if self.use_sem:
            H = self.sem(feats)  # (N, B, L, L)
            W = self.effective_w() * self.masks  # (N, L, L)
            logits = logits + torch.einsum("nbij,nij->nbi", H, W)
        return feats, logits

    def final_logits(self, logits):
        N, B, L = logits.shape
        return logits.gather(0, self.owner.view(1, 1, L).expand(1, B, L)).squeeze(0)

    def forward(self, input_ids, attention_mask):
        _, logits = self.player_logits(self.encoder(attention_mask, input_ids=input_ids))
        return self.final_logits(logits)
