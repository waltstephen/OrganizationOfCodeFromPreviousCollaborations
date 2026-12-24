"""MAPPO training of the DALA actor and critics."""
from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch

from .episode import Step
from .networks import DALAPolicy, pad


@dataclass
class PPOConfig:
    lr: float = 3e-4
    epochs: int = 4
    minibatch: int = 64
    clip: float = 0.2  # PPO clip epsilon
    clip_vf: float = 0.2  # value-loss clip epsilon
    c1: float = 0.5  # value-loss weight
    c2: float = 0.01  # entropy weight
    gamma: float = 0.99
    lam: float = 0.95
    max_grad_norm: float = 0.5


def compute_targets(episodes: list[list[Step]], n_agents: int, cfg: PPOConfig) -> None:
    """Monte-Carlo returns R_i(t) and GAE advantages A_i(t) along every agent's trajectory."""
    for ep in episodes:
        for i in range(n_agents):
            seq = sorted((s for s in ep if s.agent == i), key=lambda s: s.t)
            ret, gae, next_v = 0.0, 0.0, 0.0
            for s in reversed(seq):
                ret = s.reward + cfg.gamma * ret
                delta = s.reward + cfg.gamma * next_v - s.v_old
                gae = delta + cfg.gamma * cfg.lam * gae
                s.ret, s.adv, next_v = ret, gae, s.v_old


def ppo_update(policy: DALAPolicy, opt: torch.optim.Optimizer, episodes: list[list[Step]], cfg: PPOConfig,
               device: str) -> dict:
    steps = [s for ep in episodes for s in ep]
    adv = np.array([s.adv for s in steps])
    mu, sd = adv.mean(), adv.std() + 1e-8
    stats: dict[str, list[float]] = {"l_clip": [], "l_vf": [], "l_value_msg": [], "entropy": [], "approx_kl": []}
    for _ in range(cfg.epochs):
        random.shuffle(steps)
        for b in range(0, len(steps), cfg.minibatch):
            mb = steps[b:b + cfg.minibatch]
            w, wm = pad([s.word_emb for s in mb], device)
            o, om = pad([s.obs_emb for s in mb], device)
            m, mm = pad([s.msg_emb for s in mb], device)
            rnd = torch.tensor([s.t - 1 for s in mb], device=device)
            act = torch.zeros(wm.shape, dtype=torch.long, device=device)
            lp_old = torch.zeros(wm.shape, device=device)
            for k, s in enumerate(mb):
                act[k, :len(s.actions)] = s.actions.to(device)
                lp_old[k, :len(s.actions)] = s.logp_old.to(device)
            A = torch.tensor([(s.adv - mu) / sd for s in mb], device=device, dtype=torch.float32).unsqueeze(1)
            R = torch.tensor([s.ret for s in mb], device=device, dtype=torch.float32)
            V_old = torch.tensor([s.v_old for s in mb], device=device, dtype=torch.float32)

            dist = torch.distributions.Categorical(logits=policy.actor(w, wm, o, om, rnd))
            lp = dist.log_prob(act)
            ratio = torch.exp(lp - lp_old)  # per annotated word (token-level PPO)
            surr = torch.min(ratio * A, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * A)
            l_clip = (surr * wm).sum() / wm.sum()  # clipped surrogate
            ent = (dist.entropy() * wm).sum() / wm.sum()
            V = policy.critic.state_value(o, om)
            V_clip = V_old + (V - V_old).clamp(-cfg.clip_vf, cfg.clip_vf)
            l_vf = torch.max((V - R) ** 2, (V_clip - R) ** 2).mean()  # clipped value loss
            # Message-value regression on broadcast messages only: v(m, o) predicts the team return *if m is
            # broadcast*; silenced candidates' returns say nothing about broadcasting them.
            sent = torch.tensor([s.broadcast for s in mb], device=device, dtype=torch.float32)
            err = (policy.critic.msg_value(m, mm, o, om) - R) ** 2
            l_msg = (err * sent).sum() / sent.sum().clamp(min=1.0)
            loss = -(l_clip - cfg.c1 * l_vf + cfg.c2 * ent) + l_msg  # maximise clipped surrogate + entropy, minimise value and message losses
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm)
            opt.step()
            stats["l_clip"].append(l_clip.item())
            stats["l_vf"].append(l_vf.item())
            stats["l_value_msg"].append(l_msg.item())
            stats["entropy"].append(ent.item())
            stats["approx_kl"].append(((lp_old - lp) * wm).sum().item() / wm.sum().item())
    return {k: float(np.mean(v)) for k, v in stats.items()}
