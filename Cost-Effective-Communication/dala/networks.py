"""Actor (prompt-annotation policy) and critics (state value V(o) and message-conditioned value v(m, o)).

Text is embedded by a frozen pretrained encoder (BAAI/bge-small-en-v1.5); only the small heads below are trained.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

LEVELS = torch.arange(1, 11, dtype=torch.float32) / 10.0  # importance weights 0.1 ... 1.0


class FrozenEncoder:
    """Token-level text features phi(.) from a frozen bi-encoder; long texts are encoded in 510-token chunks."""

    def __init__(self, name: str = "BAAI/bge-small-en-v1.5", device: str = "cpu", max_chunks: int = 4):
        self.tok = AutoTokenizer.from_pretrained(name)
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self.model = AutoModel.from_pretrained(name, dtype=dtype).to(device).eval()
        self.device, self.max_chunks, self.dim = device, max_chunks, self.model.config.hidden_size

    @torch.no_grad()
    def _run(self, chunks: list[list[int]]) -> list[torch.Tensor]:
        out: list[torch.Tensor] = []
        cls, sep, pad = self.tok.cls_token_id, self.tok.sep_token_id, self.tok.pad_token_id
        for s in range(0, len(chunks), 128):
            batch = [[cls] + c + [sep] for c in chunks[s:s + 128]]
            width = max(len(b) for b in batch)
            ids = torch.tensor([b + [pad] * (width - len(b)) for b in batch], device=self.device)
            mask = (ids != pad).long()
            h = self.model(input_ids=ids, attention_mask=mask).last_hidden_state
            out.extend(h[k, 1:len(b) - 1].float().cpu() for k, b in enumerate(batch))
        return out

    def tokens(self, texts: list[str]) -> list[torch.Tensor]:
        """Per-text [L, d] token embeddings (L >= 1)."""
        ids = [self.tok.encode(t, add_special_tokens=False) or [self.tok.unk_token_id] for t in texts]
        chunks, owner = [], []
        for k, seq in enumerate(ids):
            for c in range(0, min(len(seq), 510 * self.max_chunks), 510):
                chunks.append(seq[c:c + 510])
                owner.append(k)
        embs = self._run(chunks)
        res: list[list[torch.Tensor]] = [[] for _ in texts]
        for k, e in zip(owner, embs):
            res[k].append(e)
        return [torch.cat(r, 0).half() for r in res]

    def words(self, word_lists: list[list[str]]) -> list[torch.Tensor]:
        """Per-text [W, d] word embeddings (mean of each word's sub-tokens)."""
        res = []
        for words in word_lists:
            parts = []
            for c in range(0, len(words), 200):
                enc = self.tok(words[c:c + 200], is_split_into_words=True, add_special_tokens=False)
                wid = enc.word_ids()
                h = self._run([enc["input_ids"][:510]])[0]
                pooled = torch.zeros(len(words[c:c + 200]), self.dim)
                count = torch.zeros(len(words[c:c + 200]), 1)
                for pos, w in enumerate(wid[:510]):
                    if w is not None:
                        pooled[w] += h[pos]
                        count[w] += 1
                parts.append(pooled / count.clamp(min=1))
            res.append(torch.cat(parts, 0).half())
        return res


def pad(seqs: list[torch.Tensor], device) -> tuple[torch.Tensor, torch.Tensor]:
    width = max(s.shape[0] for s in seqs)
    x = torch.zeros(len(seqs), width, seqs[0].shape[1], device=device)
    m = torch.zeros(len(seqs), width, dtype=torch.bool, device=device)
    for k, s in enumerate(seqs):
        x[k, :s.shape[0]] = s.to(device, torch.float32)
        m[k, :s.shape[0]] = True
    return x, m


def masked_mean(x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    return (x * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True).clamp(min=1)


class AttnPool(nn.Module):
    def __init__(self, h: int):
        super().__init__()
        self.score = nn.Linear(h, 1)

    def forward(self, x, m):
        s = self.score(x).squeeze(-1).masked_fill(~m, -1e9)
        return (torch.softmax(s, -1).unsqueeze(-1) * x).sum(1)


class Actor(nn.Module):
    """pi_theta_i: per-word categorical distribution over importance weights 0.1..1.0 for the agent's problem text,
    conditioned on the agent's current observation o_i(t) and the round index."""

    def __init__(self, d: int, h: int = 128, max_rounds: int = 8):
        super().__init__()
        self.word = nn.Linear(d, h)
        self.ctx = nn.Linear(d, h)
        self.rnd = nn.Embedding(max_rounds, h)
        self.mix = nn.TransformerEncoderLayer(h, 4, 2 * h, dropout=0.0, batch_first=True)
        self.head = nn.Linear(h, len(LEVELS))
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, words, wmask, obs, omask, rnd) -> torch.Tensor:
        ctx = self.ctx(masked_mean(obs, omask)) + self.rnd(rnd)
        x = torch.relu(self.word(words)) + ctx.unsqueeze(1)
        x = self.mix(x, src_key_padding_mask=~wmask)
        return self.head(x)  # [B, W, levels]


class Critic(nn.Module):
    """V_theta_i(o) (MAPPO state value) and message-conditioned value v_i(m, o) = g_V(phi_M(m) (+) phi_O(o)),
    where (+) is cross-attention from message tokens to observation tokens."""

    def __init__(self, d: int, h: int = 256):
        super().__init__()
        self.obs = nn.Linear(d, h)
        self.msg = nn.Linear(d, h)
        self.obs_pool = AttnPool(h)
        self.cross = nn.MultiheadAttention(h, 4, batch_first=True)
        self.v_state = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))
        self.g_v = nn.Sequential(nn.Linear(3 * h, h), nn.ReLU(), nn.Linear(h, 1))

    def state_value(self, obs, omask) -> torch.Tensor:
        return self.v_state(self.obs_pool(torch.relu(self.obs(obs)), omask)).squeeze(-1)

    def msg_value(self, msg, mmask, obs, omask) -> torch.Tensor:
        o = torch.relu(self.obs(obs))
        q = torch.relu(self.msg(msg))
        att, _ = self.cross(q, o, o, key_padding_mask=~omask)
        fused = torch.cat([masked_mean(q, mmask), masked_mean(att, mmask), self.obs_pool(o, omask)], -1)
        return self.g_v(fused).squeeze(-1)


class DALAPolicy(nn.Module):
    """Theta = {theta_1..theta_N} with theta_1 = ... = theta_N: the agents are homogeneous, so the actor and critics are
    shared across agents (the default parameter sharing of MAPPO, Yu et al. 2022), which triples the training data
    per network."""

    def __init__(self, d: int):
        super().__init__()
        self.actor = Actor(d)
        self.critic = Critic(d)
