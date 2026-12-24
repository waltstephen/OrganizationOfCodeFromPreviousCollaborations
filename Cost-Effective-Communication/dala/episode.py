"""DALA multi-agent episodes: annotated prompting -> candidate messages -> value-density bids -> tiered content ->
budget-constrained VCG auction -> broadcast. Batched over problems: every LLM stage is one concurrent batch of API calls."""
from __future__ import annotations

import zlib
from dataclasses import dataclass, field

import numpy as np
import torch

from . import prompts
from .auction import Budget, vcg_auction
from .data import Problem, agent_view, extract_answer, is_correct, majority_vote
from .llm import ChatLLM
from .networks import LEVELS, DALAPolicy, FrozenEncoder, pad

TIER_ORDER = ["full", "summary", "keywords", "silence"]


@dataclass
class DALAConfig:
    n_agents: int = 3
    rounds: int = 3  # T generation rounds; an auction follows each of the first T-1 rounds
    info: str = "full"  # "full" | "distributed"
    episode_budget: int = 512  # B_episode (tokens of broadcast messages per problem)
    hard_cap: int = 320  # B_hard
    alpha: float = 1.0
    beta: float = 10.0
    temperature: float = 0.7
    max_tokens: int = 512
    bid: str = "density"  # "density" (default) | "raw" (w/o value density) | "length" (w/o value learning)
    tiers: bool = True  # False: Full vs Silence only (w/o tiered content)
    dynamic_budget: bool = True  # False: fixed per-round budget (w/o dynamic budget)
    warn_frac: float = 0.25  # budget warning when less than this fraction of B_episode is left
    eps: float = 1e-6


@dataclass
class Thresholds:
    """tau_keywords = 0+, tau_summary = R/3, tau_full = 2R/3 where R is the upper end of the positive value-density
    range, calibrated (90th percentile of positive rho) on the optimisation set and then frozen."""
    R: float | None = None

    def tier(self, rho: float, tiers: bool) -> str:
        if rho <= 0:
            return "silence"
        if not tiers or rho >= 2 * self.R / 3:
            return "full"
        return "summary" if rho >= self.R / 3 else "keywords"

    @staticmethod
    def calibrate(rhos: list[float]) -> float:
        pos = [r for r in rhos if r > 0]
        return float(np.quantile(pos, 0.9)) if pos else 1.0


@dataclass
class Step:
    """One (problem, agent, round) transition used by MAPPO."""
    agent: int
    t: int
    word_emb: torch.Tensor
    obs_emb: torch.Tensor
    msg_emb: torch.Tensor
    actions: torch.Tensor
    logp_old: torch.Tensor  # per-word log-probs
    v_old: float
    reward: float = 0.0
    ret: float = 0.0
    adv: float = 0.0
    broadcast: bool = False  # m_i(t) won the auction; v(m, o) is the return *if m is broadcast*


@dataclass
class _Ep:
    problem: Problem
    budget: Budget
    views: list[str]
    lines: list[list[list[str]]]  # per agent: lines -> words
    prev: list[str | None]
    broadcasts: list[str] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    llm_calls: int = 0
    api_errors: int = 0
    log: list[dict] = field(default_factory=list)


def _seed(*parts) -> int:
    return zlib.crc32("|".join(map(str, parts)).encode()) & 0x7FFFFFFF


def _annotate(lines: list[list[str]], weights: list[float]) -> str:
    out, k = [], 0
    for ws in lines:
        out.append(" ".join(f"{w} [{weights[k + j]:.1f}]" for j, w in enumerate(ws)))
        k += len(ws)
    return "\n".join(out)


def _obs_text(ep: _Ep, i: int, cfg: DALAConfig) -> str:
    """o_i(t): the agent's (un-annotated) view, own previous answer, broadcast channel and budget state."""
    return prompts.dala_candidate(ep.views[i], ep.problem.kind, cfg.info == "distributed", ep.prev[i], ep.broadcasts,
                                  ep.budget.remaining, ep.budget.episode,
                                  ep.budget.remaining < cfg.warn_frac * ep.budget.episode)


class DALARunner:
    def __init__(self, llm: ChatLLM, enc: FrozenEncoder, policy: DALAPolicy, thr: Thresholds, cfg: DALAConfig,
                 device: str = "cpu"):
        self.llm, self.enc, self.policy, self.thr, self.cfg, self.device = llm, enc, policy, thr, cfg, device
        self.rhos_seen: list[float] = []

    # ------------------------------------------------------------------ helpers
    def _generate(self, eps: list[_Ep], reqs: list[tuple[int, list[dict], int]], temperature: float,
                  max_tokens: int) -> list[str]:
        """reqs: (episode index, conversation, seed). Token usage is charged to the episode."""
        gens = self.llm.chat([c for _, c, _ in reqs], temperature=temperature, max_tokens=max_tokens,
                             seeds=[s for _, _, s in reqs])
        for (e, _, _), g in zip(reqs, gens):
            eps[e].prompt_tokens += g.prompt_tokens
            eps[e].completion_tokens += g.completion_tokens
            eps[e].llm_calls += 1
            eps[e].api_errors += g.error is not None
        return [g.texts[0].strip() for g in gens]

    def _reformat(self, eps, items: list[tuple[int, int, str, int]]) -> list[str]:
        """items: (episode, agent, tier, round) -> formatted text of the candidate message in that tier."""
        out: list[str] = [""] * len(items)
        for tier in ("summary", "keywords"):
            idx = [k for k, it in enumerate(items) if it[2] == tier]
            reqs = [(items[k][0], prompts.dala_tier(eps[items[k][0]].log[-1]["agents"][items[k][1]]["candidate"],
                                                    tier), _seed(eps[items[k][0]].problem.pid, items[k][1],
                                                                 items[k][3], tier)) for k in idx]
            texts = self._generate(eps, reqs, 0.0, prompts.TIER_MAX_TOKENS[tier])
            for k, t in zip(idx, texts):
                out[k] = t
        return out

    def _values(self, obs: list[torch.Tensor], msgs: list[torch.Tensor]) -> tuple[list[float], list[float]]:
        """State values V(o) and message-conditioned values v(m, o) for a batch."""
        critic = self.policy.critic
        o, om = pad(obs, self.device)
        m, mm = pad(msgs, self.device)
        with torch.no_grad():
            return critic.state_value(o, om).tolist(), critic.msg_value(m, mm, o, om).tolist()

    # ------------------------------------------------------------------ episode
    def run(self, problems: list[Problem], sample: bool, keep_steps: bool) -> tuple[list[dict], list[list[Step]]]:
        cfg, N, T = self.cfg, self.cfg.n_agents, self.cfg.rounds
        eps: list[_Ep] = []
        for p in problems:
            views = [agent_view(p, i, N, cfg.info) for i in range(N)]
            eps.append(_Ep(p, Budget(cfg.episode_budget, T - 1, cfg.hard_cap, cfg.dynamic_budget), views,
                           [[ln.split() for ln in v.split("\n")] for v in views], [None] * N))
        word_embs = [self.enc.words([sum(ep.lines[i], []) for ep in eps]) for i in range(N)]
        steps: list[list[Step]] = [[] for _ in eps]
        for t in range(1, T + 1):
            # ---- observations o_i(t) and actor annotation
            obs_txt = [[_obs_text(ep, i, cfg) for i in range(N)] for ep in eps]
            obs_emb = [self.enc.tokens([obs_txt[e][i] for e in range(len(eps))]) for i in range(N)]
            ann: list[list[str]] = [[""] * N for _ in eps]
            acts: list[list[tuple]] = [[None] * N for _ in eps]
            for i in range(N):
                w, wm = pad(word_embs[i], self.device)
                o, om = pad(obs_emb[i], self.device)
                rnd = torch.full((len(eps),), t - 1, device=self.device, dtype=torch.long)
                with torch.no_grad():
                    logits = self.policy.actor(w, wm, o, om, rnd)
                dist = torch.distributions.Categorical(logits=logits)
                a = dist.sample() if sample else logits.argmax(-1)
                logp = dist.log_prob(a)
                for e in range(len(eps)):
                    nw = word_embs[i][e].shape[0]
                    act = a[e, :nw].cpu()
                    acts[e][i] = (act, logp[e, :nw].cpu())
                    ann[e][i] = _annotate(eps[e].lines[i], LEVELS[act].tolist())
            # ---- candidate messages m_i(t)
            reqs = []
            for e, ep in enumerate(eps):
                for i in range(N):
                    user = prompts.dala_candidate(ann[e][i], ep.problem.kind, cfg.info == "distributed", ep.prev[i],
                                                  ep.broadcasts, ep.budget.remaining, ep.budget.episode,
                                                  ep.budget.remaining < cfg.warn_frac * ep.budget.episode)
                    reqs.append((e, [{"role": "system", "content": prompts.dala_system(i, N)},
                                     {"role": "user", "content": user}], _seed(ep.problem.pid, i, t, "cand")))
            cands = self._generate(eps, reqs, cfg.temperature, cfg.max_tokens)
            for e, ep in enumerate(eps):
                rec = {"round": t, "agents": []}
                for i in range(N):
                    c = cands[e * N + i]
                    ans = extract_answer(ep.problem.kind, c)
                    rec["agents"].append({"candidate": c, "answer": ans, "correct": is_correct(ep.problem, ans),
                                          "L": self.llm.n_tokens(c)})
                ep.log.append(rec)
            # ---- values, value density, bids
            msg_emb = [self.enc.tokens([cands[e * N + i] for e in range(len(eps))]) for i in range(N)]
            vals = [self._values(obs_emb[i], msg_emb[i]) for i in range(N)]
            for e, ep in enumerate(eps):
                rec = ep.log[-1]
                if cfg.bid == "length":  # w/o value learning: heuristic value proportional to message length
                    v = np.array([float(a["L"]) for a in rec["agents"]])
                else:
                    v = np.array([vals[i][1][e] for i in range(N)])
                z = (v - v.mean()) / (v.std() + cfg.eps)
                for i, a in enumerate(rec["agents"]):
                    rho = float(z[i]) if cfg.bid == "raw" else float(z[i]) / max(a["L"], 1)
                    a.update(v=float(vals[i][1][e]), V=float(vals[i][0][e]), rho=rho, bid=max(0.0, rho))
                    self.rhos_seen.append(rho)
                if keep_steps:
                    for i in range(N):
                        steps[e].append(Step(i, t, word_embs[i][e], obs_emb[i][e], msg_emb[i][e], acts[e][i][0],
                                             acts[e][i][1], float(vals[i][0][e])))
            if t == T:
                break
            # ---- tiered content + budget-driven compression + VCG auction
            if self.thr.R is None:
                self.thr.R = Thresholds.calibrate([a["rho"] for ep in eps for a in ep.log[-1]["agents"]])
            final: dict[tuple[int, int], str] = {}
            pending: list[tuple[int, int, str, int]] = []
            for e, ep in enumerate(eps):
                for i, a in enumerate(ep.log[-1]["agents"]):
                    a["tier0"] = a["tier"] = self.thr.tier(a["rho"], cfg.tiers)
                    if a["tier"] == "full":
                        final[(e, i)] = a["candidate"]
                    elif a["tier"] != "silence":
                        pending.append((e, i, a["tier"], t))
            while True:
                for (e, i, _, _), txt in zip(pending, self._reformat(eps, pending)):
                    final[(e, i)] = txt
                pending = []
                for e, ep in enumerate(eps):  # compress messages that do not fit B_max, down to silence
                    cap = ep.budget.cap(t)
                    for i, a in enumerate(ep.log[-1]["agents"]):
                        if a["tier"] != "silence" and not final[(e, i)]:  # API refusal -> nothing to send
                            a["tier"] = "silence"
                        if a["tier"] == "silence" or self.llm.n_tokens(final[(e, i)]) <= cap:
                            continue
                        nxt = TIER_ORDER[TIER_ORDER.index(a["tier"]) + 1] if cfg.tiers else "silence"
                        a["tier"] = nxt
                        if nxt != "silence":
                            pending.append((e, i, nxt, t))
                if not pending:
                    break
            for e, ep in enumerate(eps):
                rec, cap = ep.log[-1], ep.budget.cap(t)
                speak = [i for i, a in enumerate(rec["agents"]) if a["tier"] != "silence"]
                lengths = {i: self.llm.n_tokens(final[(e, i)]) for i in speak}
                res = vcg_auction({i: rec["agents"][i]["bid"] for i in speak}, lengths, cap)
                ep.budget.spend(res.cost)
                for s in steps[e]:
                    if s.t == t and s.agent in res.winners:
                        s.broadcast = True
                rec.update(cap=cap, winners=res.winners, cost=res.cost)
                for i, a in enumerate(rec["agents"]):
                    a["message"] = final.get((e, i))
                    a["msg_len"] = lengths.get(i)
                    a["won"] = i in res.winners
                    a["payment"] = res.payments.get(i, 0.0)
                for j in res.winners:
                    ep.broadcasts.append(f"[Round {t}] Agent {j + 1} ({rec['agents'][j]['tier']}): {final[(e, j)]}")
            for e, ep in enumerate(eps):
                for i in range(N):
                    ep.prev[i] = cands[e * N + i]
        # ---- rewards r_i(t) = alpha * Delta_task(t) - beta * p_i(t) * 1[i in W_t]
        results = []
        for e, ep in enumerate(eps):
            G = [0.0] + [float(np.mean([a["correct"] for a in rec["agents"]])) for rec in ep.log]
            for s in steps[e]:
                a = ep.log[s.t - 1]["agents"][s.agent]
                s.reward = cfg.alpha * (G[s.t] - G[s.t - 1]) - cfg.beta * (a.get("payment", 0.0) if a.get("won")
                                                                             else 0.0)
            final_answers = [a["answer"] for a in ep.log[-1]["agents"]]
            pred = majority_vote(ep.problem.kind, final_answers)
            results.append({
                "pid": ep.problem.pid, "gold": ep.problem.answer, "pred": pred,
                "correct": is_correct(ep.problem, pred), "subject": ep.problem.subject,
                "prompt_tokens": ep.prompt_tokens, "completion_tokens": ep.completion_tokens,
                "total_tokens": ep.prompt_tokens + ep.completion_tokens, "llm_calls": ep.llm_calls,
                "api_errors": ep.api_errors,
                "comm_tokens": ep.budget.spent, "n_broadcast": sum(len(r.get("winners", [])) for r in ep.log),
                "rounds": ep.log,
            })
        return results, steps
