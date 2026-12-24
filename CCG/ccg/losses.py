"""Training objectives of CCG."""
import torch
import torch.nn.functional as F

EPS = 1e-6


def weighted_bce(logits, y, alpha=None):
    """L_base: -1/N sum_n sum_l alpha(l) [y log s + (1-y) log(1-s)]."""
    loss = F.binary_cross_entropy_with_logits(logits.float(), y, reduction="none")
    if alpha is not None:
        loss = loss * alpha
    return loss.sum(1).mean()


def causal_graph_loss(w, w_tilde, psi, lam, l0_eps=0.05):
    """L_causal: sum_{i!=j} Psi_ij (w_ij - w~_ij)^2 + lam * sum_i |w_ii|_0.
    |.|_0 is relaxed to the smooth surrogate 1 - exp(-w^2 / eps^2) so it can be minimised by SGD."""
    off = 1.0 - torch.eye(w.shape[0], device=w.device)
    fit = (psi * off * (w - w_tilde) ** 2).sum()
    l0 = (1.0 - torch.exp(-torch.diagonal(w) ** 2 / l0_eps ** 2)).sum()
    return fit + lam * l0, fit.detach(), l0.detach()


def bern_kl(p, q):
    p = p.clamp(EPS, 1 - EPS)
    q = q.clamp(EPS, 1 - EPS)
    return p * (p.log() - q.log()) + (1 - p) * ((1 - p).log() - (1 - q).log())


def bern_js(p, q):
    m = 0.5 * (p + q)
    return 0.5 * bern_kl(p, m) + 0.5 * bern_kl(q, m)


def curiosity_reward(p, p_cf, y, owner, freq, beta, gamma_r):
    """Counterfactual curiosity reward C_k(x) of every player, averaged over the batch.

    p, p_cf : (N, B, L) player prediction probabilities on x and on x_cf
    Rare-label accuracy term: expectation of 1{a_l = y_l}/(1+freq(l)) under the player's Bernoulli
    policy a_l ~ pi_k(x)_l (exact policy-gradient objective, since the reward is additive over labels).
    Diversity term: KL(pi_k(x)_l || mean_{k'!=k} pi_k'(x)_l), the other players' policy held fixed.
    Counterfactual consistency: C_k^cf = -JS(pi_k(x)_l || pi_k(x_cf)_l).
    All terms are averaged over the player's own labels L_k. Returns (sum_k C_k, per-term means).
    """
    N = p.shape[0]
    own = (owner.view(1, -1) == torch.arange(N, device=p.device).view(-1, 1)).float()  # (N, L)
    size = own.sum(1).clamp(min=1).view(N, 1)
    avg = lambda t: (t * own.unsqueeze(1)).sum(-1) / size  # (N, B)
    acc = avg((p * y + (1 - p) * (1 - y)) / (1.0 + freq))
    if N > 1:
        q = ((p.sum(0, keepdim=True) - p) / (N - 1)).detach()
        div = avg(bern_kl(p, q))
    else:
        div = torch.zeros_like(acc)
    cf = -avg(bern_js(p, p_cf))
    R = acc + beta * div + gamma_r * cf
    return R.sum(0).mean(), {"r_acc": acc.mean().item(), "r_div": div.mean().item(), "r_cf": cf.mean().item()}


def invariance_loss(feats):
    """L_inv: sum_k sum_{m<n} ||h_k(x^(m)) - h_k(x^(n))||^2, batch-averaged.
    feats: (M, N, B, d). The squared norm is divided by d (a constant loss weight)."""
    M = feats.shape[0]
    d = feats.shape[-1]
    total = feats.new_zeros(())
    for m in range(M):
        for n in range(m + 1, M):
            total = total + ((feats[m] - feats[n]) ** 2).sum(-1).mean(-1).sum() / d
    return total
