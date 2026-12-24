"""Baselines, run with the same LLM backbone as DALA:
single agent  -- Vanilla, CoT, Self-Consistency (SC), PHP (progressive-hint prompting);
multi-agent   -- LLM-Debate (Du et al. 2023), full broadcast of every agent's answer each round."""
from __future__ import annotations

import zlib

from . import prompts
from .data import Problem, agent_view, extract_answer, is_correct, majority_vote
from .llm import ChatLLM


def _seed(*parts) -> int:
    return zlib.crc32("|".join(map(str, parts)).encode()) & 0x7FFFFFFF


def _result(p: Problem, pred, prompt_tokens: int, completion_tokens: int, calls: int, api_errors: int,
            **extra) -> dict:
    return {"pid": p.pid, "gold": p.answer, "pred": pred, "correct": is_correct(p, pred), "subject": p.subject,
            "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens, "llm_calls": calls, "api_errors": api_errors,
            **extra}


def run_single(llm: ChatLLM, problems: list[Problem], method: str, sc_samples: int = 5,
               max_tokens: int = 512) -> list[dict]:
    if method in ("vanilla", "cot"):
        build = prompts.vanilla if method == "vanilla" else prompts.cot
        gens = llm.chat([build(p.full_text(), p.kind) for p in problems], temperature=0.0, max_tokens=max_tokens,
                        seeds=[_seed(p.pid, method) for p in problems])
        return [_result(p, extract_answer(p.kind, g.texts[0]), g.prompt_tokens, g.completion_tokens, 1,
                        int(g.error is not None), response=g.texts[0]) for p, g in zip(problems, gens)]
    if method == "sc":
        gens = llm.chat([prompts.cot(p.full_text(), p.kind) for p in problems], temperature=0.7,
                        max_tokens=max_tokens, n=sc_samples, seeds=[_seed(p.pid, "sc") for p in problems])
        out = []
        for p, g in zip(problems, gens):
            answers = [extract_answer(p.kind, t) for t in g.texts]
            out.append(_result(p, majority_vote(p.kind, answers), g.prompt_tokens, g.completion_tokens, 1,
                               int(g.error is not None), answers=answers, responses=g.texts))
        return out
    raise ValueError(method)


def run_php(llm: ChatLLM, problems: list[Problem], max_rounds: int = 4, max_tokens: int = 512) -> list[dict]:
    """Progressive-Hint Prompting: base CoT answer, then re-answer with all previous answers as hints until two
    consecutive answers agree (or max_rounds hint rounds)."""
    gens = llm.chat([prompts.cot(p.full_text(), p.kind) for p in problems], temperature=0.0, max_tokens=max_tokens,
                    seeds=[_seed(p.pid, "php", 0) for p in problems])
    state = [{"answers": [extract_answer(p.kind, g.texts[0])], "pt": g.prompt_tokens, "ct": g.completion_tokens,
              "calls": 1, "err": int(g.error is not None)} for p, g in zip(problems, gens)]
    active = list(range(len(problems)))
    for r in range(1, max_rounds + 1):
        if not active:
            break
        convs = [prompts.php_followup(problems[k].full_text(), problems[k].kind,
                                      [str(a) for a in state[k]["answers"] if a is not None] or ["unknown"])
                 for k in active]
        gens = llm.chat(convs, temperature=0.0, max_tokens=max_tokens, seeds=[_seed(problems[k].pid, "php", r)
                                                                              for k in active])
        nxt = []
        for k, g in zip(active, gens):
            s = state[k]
            s["pt"] += g.prompt_tokens
            s["ct"] += g.completion_tokens
            s["calls"] += 1
            s["err"] += g.error is not None
            a = extract_answer(problems[k].kind, g.texts[0])
            same = a is not None and a == s["answers"][-1]
            s["answers"].append(a)
            if not same:
                nxt.append(k)
        active = nxt
    return [_result(p, s["answers"][-1], s["pt"], s["ct"], s["calls"], s["err"], answers=s["answers"])
            for p, s in zip(problems, state)]


def run_debate(llm: ChatLLM, problems: list[Problem], n_agents: int = 3, rounds: int = 3, info: str = "full",
               temperature: float = 0.7, max_tokens: int = 512) -> list[dict]:
    """LLM-Debate: every agent's full response is broadcast to all others after each of the first T-1 rounds;
    agents keep their own dialogue history; final answer = plurality vote of the last round."""
    distributed = info == "distributed"
    views = [[agent_view(p, i, n_agents, info) for i in range(n_agents)] for p in problems]
    convs = [[[{"role": "user", "content": prompts.debate_first(views[e][i], p.kind, distributed)}]
              for i in range(n_agents)] for e, p in enumerate(problems)]
    resp: list[list[list[str]]] = [[[] for _ in range(n_agents)] for _ in problems]
    pt = [0] * len(problems)
    ct = [0] * len(problems)
    comm = [0] * len(problems)
    err = [0] * len(problems)
    for t in range(1, rounds + 1):
        if t > 1:
            for e, p in enumerate(problems):
                for i in range(n_agents):
                    others = [resp[e][j][-1] for j in range(n_agents) if j != i]
                    convs[e][i].append({"role": "user", "content": prompts.debate_followup(views[e][i], p.kind,
                                                                                           others)})
        flat = [convs[e][i] for e in range(len(problems)) for i in range(n_agents)]
        seeds = [_seed(problems[e].pid, i, t, "debate") for e in range(len(problems)) for i in range(n_agents)]
        gens = llm.chat(flat, temperature=temperature, max_tokens=max_tokens, seeds=seeds)
        for k, g in enumerate(gens):
            e, i = divmod(k, n_agents)
            text = g.texts[0].strip()
            pt[e] += g.prompt_tokens
            ct[e] += g.completion_tokens
            err[e] += g.error is not None
            convs[e][i].append({"role": "assistant", "content": text})
            resp[e][i].append(text)
            if t < rounds:  # broadcast volume, counted once per message as for DALA's C(t)
                comm[e] += llm.n_tokens(text)
    out = []
    for e, p in enumerate(problems):
        per_round = [[extract_answer(p.kind, resp[e][i][t]) for i in range(n_agents)] for t in range(rounds)]
        pred = majority_vote(p.kind, per_round[-1])
        out.append(_result(p, pred, pt[e], ct[e], n_agents * rounds, err[e], comm_tokens=comm[e],
                           n_broadcast=n_agents * (rounds - 1), answers=per_round,
                           agent_correct=[[is_correct(p, a) for a in r] for r in per_round], responses=resp[e]))
    return out
