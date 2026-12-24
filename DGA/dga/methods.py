"""Policy-update rules: Diffusion-Gibbs Alignment (DGA) and diffu-GRPO (d1 baseline).

Both operate on a list of rollout groups produced by `train.py`. A group holds one prompt, K completions
sampled from the current policy p_theta_old and their verifier rewards.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .llada import MASK_ID, set_gradient_checkpointing


@dataclass
class Group:
    prompt_ids: torch.Tensor  # (P,)
    completion_ids: torch.Tensor  # (K, L)
    completion_mask: torch.Tensor  # (K, L) 1 up to and including the first EOS
    rewards: torch.Tensor  # (K,) float32

    @property
    def input_ids(self):
        k = self.completion_ids.size(0)
        return torch.cat([self.prompt_ids.unsqueeze(0).expand(k, -1), self.completion_ids], dim=1)


def _adapter_params(model, name):
    return [p for n, p in model.named_parameters() if f".{name}." in n and "lora_" in n]


def _adamw(params, cfg, lr):
    return torch.optim.AdamW(params, lr=lr, betas=tuple(cfg["adam_betas"]), weight_decay=cfg["weight_decay"])


def _logits(model, ids):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model(ids).logits


# =========================================================================================== diffu-GRPO
class DiffuGRPO:
    """d1 diffu-GRPO (Zhao et al., 2025):
      * per-token log-prob = one-step mean-field estimate: the completion is fully masked and every prompt
        token is masked with prob p_mask_prompt (a fresh random mask per inner iteration);
      * advantages A_i = r_i - mean(r_group);
      * PPO-clipped surrogate with ratio clip epsilon, k3 KL to the reference (LoRA disabled) with weight beta;
      * mu = num_iterations policy-gradient inner updates per batch of rollouts.
    """

    def __init__(self, model, cfg):
        self.model, self.cfg = model, cfg
        self.opt = _adamw(_adapter_params(model, "policy"), cfg, cfg["lr"])

    def state(self):
        return {"opt": self.opt.state_dict()}

    def load_state(self, s):
        self.opt.load_state_dict(s["opt"])

    def _per_token_logps(self, ids, comp_len, seed):
        gen = torch.Generator(device=ids.device).manual_seed(int(seed))
        k, T = ids.shape
        prompt_index = torch.arange(T, device=ids.device) < T - comp_len
        rnd = torch.rand((k, T), generator=gen, device=ids.device)
        is_mask = (prompt_index & (rnd < self.cfg["p_mask_prompt"])) | ~prompt_index
        noisy = torch.where(is_mask, MASK_ID, ids)
        logits = _logits(self.model, noisy)[:, -comp_len:].float()
        return -F.cross_entropy(logits.transpose(1, 2), ids[:, -comp_len:], reduction="none")  # (k, L)

    def update(self, groups):
        cfg, model = self.cfg, self.model
        mu = cfg["num_iterations"]
        seeds = torch.randint(0, 2**12, (mu,)).tolist()
        model.eval()
        with torch.no_grad():
            old, ref = [], []
            for g in groups:
                ids, L = g.input_ids, g.completion_ids.size(1)
                old.append([self._per_token_logps(ids, L, s) for s in seeds])
                with model.disable_adapter():
                    ref.append([self._per_token_logps(ids, L, s) for s in seeds])
        adv = [g.rewards - g.rewards.mean() for g in groups]

        model.train()
        set_gradient_checkpointing(model, True)
        stats = {"loss": 0.0, "kl": 0.0, "clip_ratio": 0.0, "grad_norm": 0.0}
        for it in range(mu):
            self.opt.zero_grad(set_to_none=True)
            for gi, g in enumerate(groups):
                ids, L, cm = g.input_ids, g.completion_ids.size(1), g.completion_mask.float()
                logps = self._per_token_logps(ids, L, seeds[it])
                ratio = torch.exp(logps - old[gi][it])
                a = adv[gi].unsqueeze(1)
                l1, l2 = ratio * a, torch.clamp(ratio, 1 - cfg["epsilon"], 1 + cfg["epsilon"]) * a
                kl = torch.exp(ref[gi][it] - logps) - (ref[gi][it] - logps) - 1
                per_tok = -torch.min(l1, l2) + cfg["beta"] * kl
                loss = (per_tok * cm).sum() / cm.sum() / len(groups)
                loss.backward()
                stats["loss"] += loss.item() / mu
                stats["kl"] += ((kl * cm).sum() / cm.sum()).item() / mu / len(groups)
                stats["clip_ratio"] += (((l1 < l2).float() * cm).sum() / cm.sum()).item() / mu / len(groups)
            gn = torch.nn.utils.clip_grad_norm_(_adapter_params(model, "policy"), cfg["max_grad_norm"])
            stats["grad_norm"] += gn.item() / mu
            self.opt.step()
        set_gradient_checkpointing(model, False)
        model.eval()
        return stats


# =========================================================================================== DGA
class EnergyHead(torch.nn.Module):
    """Scalar projection head of the energy model E_phi(x, q): the same backbone as the policy network
    (LLaDA-8B with its own LoRA adapter), plus a distinct projection head on mean-pooled completion states."""

    def __init__(self, d_model):
        super().__init__()
        self.proj = torch.nn.Linear(d_model, 1)

    def forward(self, hidden, mask):
        pooled = (hidden.float() * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        return self.proj(pooled).squeeze(-1)


def snis_weights(energies, alpha0, gamma, ess_min_frac, max_doublings=20):
    """Clipped Boltzmann (SNIS) weights over the group energies with ESS-based temperature control.

    w_i = softmax(-E_i / alpha);  w_hat_i = min(w_i, gamma / K);  w_tilde = w_hat / sum(w_hat).
    If ESS = 1 / sum(w_tilde^2) < ess_min_frac * K the distribution is "too peaked" and alpha is doubled.
    """
    K = energies.numel()
    alpha = alpha0
    for _ in range(max_doublings + 1):
        w = torch.softmax(-energies / alpha, dim=0)
        w_hat = torch.minimum(w, torch.full_like(w, gamma / K))
        w_tilde = w_hat / w_hat.sum()
        ess = 1.0 / (w_tilde**2).sum()
        if ess >= ess_min_frac * K:
            break
        alpha *= 2.0
    return w_tilde, ess.item(), alpha


class DGA:
    """Diffusion-Gibbs Alignment.

    Step 1 (preference learning): update phi with the Bradley-Terry pairwise ranking loss
        L_Energy = -E_q E_{(i,j): R_i > R_j} log sigma((E_phi(x_j,q) - E_phi(x_i,q)) / beta)
    Step 2 (weighted diffusion alignment): SNIS weights from the energy and
        L_Total = sum_i w_i * L_MDM(x_i, q, t, m) + lambda * KL_masked(p_theta || p_ref)
    where L_MDM is LLaDA's masked-diffusion loss (t ~ U(0,1), tokens masked w.p. t, CE / t) and the KL is the
    full-vocabulary KL at the masked positions of the current noisy sequence.
    """

    def __init__(self, model, cfg, d_model):
        self.model, self.cfg = model, cfg
        # "model": learned energy E_phi (full DGA). "reward": ablation without the energy model, where the
        # importance weights use the raw group-normalised verifier reward as (negative) energy.
        self.use_energy_model = cfg["energy_source"] == "model"
        self.opt = _adamw(_adapter_params(model, "policy"), cfg, cfg["lr"])
        if self.use_energy_model:
            self.head = EnergyHead(d_model).cuda()
            self.opt_energy = torch.optim.AdamW(
                [{"params": _adapter_params(model, "energy"), "lr": cfg["energy_lr"]},
                 {"params": self.head.parameters(), "lr": cfg["energy_head_lr"]}],
                betas=tuple(cfg["adam_betas"]), weight_decay=cfg["weight_decay"])

    def state(self):
        s = {"opt": self.opt.state_dict()}
        if self.use_energy_model:
            s.update(head=self.head.state_dict(), opt_energy=self.opt_energy.state_dict())
        return s

    def load_state(self, s):
        self.opt.load_state_dict(s["opt"])
        if self.use_energy_model:
            self.head.load_state_dict(s["head"])
            self.opt_energy.load_state_dict(s["opt_energy"])

    # ------------------------------------------------------------------ energy model
    def energy(self, g):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = self.model(g.input_ids, output_hidden_states=True).hidden_states[-1]
        L = g.completion_ids.size(1)
        return self.head(hidden[:, -L:], g.completion_mask.float())

    def _pairs(self, g):
        r = g.rewards
        return (r.unsqueeze(1) > r.unsqueeze(0)).nonzero(as_tuple=False)  # rows (i, j) with R_i > R_j

    def _energy_step(self, groups):
        cfg = self.cfg
        with_pairs = [g for g in groups if len(self._pairs(g)) > 0]
        if not with_pairs:
            return None
        self.opt_energy.zero_grad(set_to_none=True)
        total = 0.0
        for g in with_pairs:
            pairs = self._pairs(g)
            E = self.energy(g)
            loss = -F.logsigmoid((E[pairs[:, 1]] - E[pairs[:, 0]]) / cfg["bt_beta"]).mean() / len(with_pairs)
            loss.backward()
            total += loss.item()
        params = _adapter_params(self.model, "energy") + list(self.head.parameters())
        torch.nn.utils.clip_grad_norm_(params, cfg["max_grad_norm"])
        self.opt_energy.step()
        return total

    @torch.no_grad()
    def _energy_eval(self, groups):
        """Energies of all samples + ranking accuracy / correct-vs-incorrect separation."""
        Es, acc_num, acc_den = [], 0, 0
        for g in groups:
            E = self.energy(g).float()
            Es.append(E)
            p = self._pairs(g)
            acc_num += (E[p[:, 0]] < E[p[:, 1]]).sum().item()
            acc_den += len(p)
        allE, allR = torch.cat(Es), torch.cat([g.rewards for g in groups])
        good, bad = allE[allR >= 1.0], allE[allR < 1.0]
        return Es, {
            "pair_acc": acc_num / acc_den if acc_den else float("nan"),
            "E_correct": good.mean().item() if len(good) else float("nan"),
            "E_incorrect": bad.mean().item() if len(bad) else float("nan"),
        }

    # ------------------------------------------------------------------ weighted diffusion alignment
    def _mdm_and_kl(self, g, w):
        """Weighted masked-diffusion loss sum_i w_i L_MDM(x_i) and the masked KL for one group."""
        ids, L = g.input_ids, g.completion_ids.size(1)
        K = ids.size(0)
        eps = 1e-3
        t = torch.rand(K, device=ids.device)
        p_mask = (1 - eps) * t + eps  # LLaDA forward process
        masked = torch.zeros_like(ids, dtype=torch.bool)
        masked[:, -L:] = torch.rand((K, L), device=ids.device) < p_mask.unsqueeze(1)
        noisy = torch.where(masked, MASK_ID, ids)
        logits = _logits(self.model, noisy)
        with torch.no_grad(), self.model.disable_adapter():
            ref_logits = _logits(self.model, noisy)
        rows, cols = masked.nonzero(as_tuple=True)
        logp = F.log_softmax(logits[rows, cols].float(), dim=-1)
        ce = -logp.gather(-1, ids[rows, cols].unsqueeze(-1)).squeeze(-1)
        # L_MDM(x_i) = (1/L) * sum_{masked} CE / p_mask   (LLaDA SFT loss, normalised by completion length)
        mdm = torch.zeros(K, device=ids.device).index_add_(0, rows, ce / p_mask[rows]) / L
        ref_logp = F.log_softmax(ref_logits[rows, cols].float(), dim=-1)
        kl = (logp.exp() * (logp - ref_logp)).sum(-1).mean()
        return (w * mdm).sum(), kl, mdm.detach()

    def _learned_energies(self, groups, stats):
        """Step 1: rank with the current E_phi, update phi on the fresh rollouts, re-score."""
        model = self.model
        model.set_adapter("energy")
        model.eval()
        _, pre = self._energy_eval(groups)  # held-out quality of E_phi on rollouts it has not been trained on
        stats.update({f"energy_pre/{k}": v for k, v in pre.items()})
        model.train()
        set_gradient_checkpointing(model, True)
        losses = [self._energy_step(groups) for _ in range(self.cfg["energy_steps"])]
        losses = [l for l in losses if l is not None]
        stats["energy_loss"] = sum(losses) / len(losses) if losses else float("nan")
        model.eval()
        energies, post = self._energy_eval(groups)
        stats.update({f"energy_post/{k}": v for k, v in post.items()})
        model.set_adapter("policy")
        return energies

    def update(self, groups):
        cfg, model = self.cfg, self.model
        stats = {}
        # ---- Step 1: exploration & ranking
        if self.use_energy_model:
            energies = self._learned_energies(groups, stats)
        else:
            energies = [-(g.rewards - g.rewards.mean()) / (g.rewards.std() + 1e-6) for g in groups]
        # ---- Step 2: weighting
        weights, ess, alphas = [], [], []
        for E in energies:
            w, e, a = snis_weights(E, cfg["alpha"], cfg["clip_gamma"], cfg["ess_min_frac"])
            weights.append(w)
            ess.append(e)
            alphas.append(a)
        K = groups[0].completion_ids.size(0)
        stats["ess_frac"] = sum(ess) / len(ess) / K
        stats["alpha"] = sum(alphas) / len(alphas)
        correct_w = [w[g.rewards >= 1.0].sum().item() for w, g in zip(weights, groups)]
        stats["weight_on_correct"] = sum(correct_w) / len(correct_w)
        # ---- Step 3: alignment (mu inner updates with fresh t, m each time)
        set_gradient_checkpointing(model, True)
        model.train()
        acc = {"loss": 0.0, "mdm": 0.0, "kl": 0.0, "grad_norm": 0.0}
        mu = cfg["num_iterations"]
        for _ in range(mu):
            self.opt.zero_grad(set_to_none=True)
            for g, w in zip(groups, weights):
                wl, kl, mdm = self._mdm_and_kl(g, w)
                loss = (wl + cfg["kl_lambda"] * kl) / len(groups)
                loss.backward()
                acc["loss"] += loss.item() / mu
                acc["mdm"] += mdm.mean().item() / mu / len(groups)
                acc["kl"] += kl.item() / mu / len(groups)
            gn = torch.nn.utils.clip_grad_norm_(_adapter_params(model, "policy"), cfg["max_grad_norm"])
            acc["grad_norm"] += gn.item() / mu
            self.opt.step()
        set_gradient_checkpointing(model, False)
        model.eval()
        stats.update(acc)
        return stats

