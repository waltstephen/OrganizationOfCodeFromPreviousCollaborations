"""Entry point (see run.sh for the full experiment schedule).

  python main.py train --benchmark gsm8k --info full --out runs/gsm8k_full
  python main.py eval  --benchmark gsm8k --info full --methods vanilla,cot,sc,php,debate,dala \
                       --policy runs/gsm8k_full/policy.pt
  python main.py summarize
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # encoder + policy nets run on CPU; never touch shared GPUs
os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parent / ".hf"))
os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(Path(__file__).resolve().parent / ".hf" / "tiktoken"))

import numpy as np  # noqa: E402

# Fixed evaluation subsets (seeded random / stratified samples of the official test splits).
EVAL_LIMITS = {"gsm8k": 300, "mmlu": 342, "multiarith": None, "svamp": None, "aqua": None, "math500": 200,
               "humaneval": None}
MAX_TOKENS = {"math500": 1536}  # generation cap per call; MATH solutions are long, every other benchmark uses 1024


def auc(scores: list[float], labels: list[bool]) -> float | None:
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return None
    s = np.array(pos)[:, None] - np.array(neg)[None, :]
    return float((s > 0).mean() + 0.5 * (s == 0).mean())


def dala_stats(results: list[dict]) -> dict:
    tiers = {k: 0 for k in ("full", "summary", "keywords", "silence")}
    tiers0 = dict(tiers)
    v, y, won = [], [], []
    for r in results:
        for rec in r["rounds"]:
            for a in rec["agents"]:
                v.append(a["v"])
                y.append(a["correct"])
                if "winners" in rec:
                    tiers[a["tier"]] += 1
                    tiers0[a["tier0"]] += 1
                    won.append(a["won"])
    n = max(1, sum(tiers.values()))
    return {"tier_final_pct": {k: 100 * c / n for k, c in tiers.items()},
            "tier_by_density_pct": {k: 100 * c / n for k, c in tiers0.items()},
            "win_rate": float(np.mean(won)) if won else None, "critic_auc_correct": auc(v, y)}


def summarize_results(results: list[dict], method: str) -> dict:
    s = {"n": len(results), "accuracy": 100 * float(np.mean([r["correct"] for r in results])),
         "total_tokens": int(sum(r["total_tokens"] for r in results)),
         "prompt_tokens": int(sum(r["prompt_tokens"] for r in results)),
         "completion_tokens": int(sum(r["completion_tokens"] for r in results)),
         "tokens_per_problem": float(np.mean([r["total_tokens"] for r in results])),
         "llm_calls_per_problem": float(np.mean([r["llm_calls"] for r in results])),
         "api_errors": int(sum(r["api_errors"] for r in results))}
    if "comm_tokens" in results[0]:
        s["comm_tokens_per_problem"] = float(np.mean([r["comm_tokens"] for r in results]))
        s["broadcasts_per_problem"] = float(np.mean([r["n_broadcast"] for r in results]))
    if method == "dala":
        s.update(dala_stats(results))
    return s


# ----------------------------------------------------------------------------- shared construction

def build_dala(args, llm, policy_path: str | None = None):
    import torch

    from dala.episode import DALAConfig, DALARunner, Thresholds
    from dala.networks import DALAPolicy, FrozenEncoder

    enc = FrozenEncoder()
    policy = DALAPolicy(enc.dim)
    thr = Thresholds()
    cfg = DALAConfig(n_agents=args.n_agents, rounds=args.rounds, info=args.info, episode_budget=args.episode_budget,
                     hard_cap=args.hard_cap, beta=args.beta, bid=args.bid, tiers=not args.no_tiers,
                     dynamic_budget=not args.static_budget,
                     max_tokens=MAX_TOKENS.get(args.benchmark, 1024))
    if policy_path:
        ck = torch.load(policy_path, map_location="cpu")
        policy.load_state_dict(ck["state_dict"])
        if ck["bid"] == cfg.bid:
            thr.R = ck["R"]
    return DALARunner(llm, enc, policy, thr, cfg)


def setup(args):
    import torch

    from dala.llm import ChatLLM

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    return ChatLLM(args.model, concurrency=args.concurrency)


# ----------------------------------------------------------------------------- train

def cmd_train(args):
    import torch

    from dala.data import load_split
    from dala.episode import Thresholds
    from dala.mappo import PPOConfig, compute_targets, ppo_update

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    llm = setup(args)
    runner = build_dala(args, llm)
    ppo = PPOConfig(epochs=args.ppo_epochs)
    opt = torch.optim.Adam(runner.policy.parameters(), lr=ppo.lr)
    train = load_split(args.benchmark, "train", seed=args.seed)
    random.Random(args.seed).shuffle(train)
    print(f"train {args.benchmark} info={args.info} model={args.model}: optimisation set {len(train)} problems, "
          f"{args.iters} x {args.batch} episodes", flush=True)
    ckpt, start = out / "checkpoint.pt", 0
    if ckpt.exists():  # resume an interrupted run after its last completed iteration
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        runner.policy.load_state_dict(ck["state_dict"])
        opt.load_state_dict(ck["opt"])
        runner.thr.R = ck["R"]
        torch.set_rng_state(ck["torch_rng"])
        start = ck["iter"] + 1
        print(f"resuming from iteration {start}", flush=True)
    mode = "a" if start else "w"
    with open(out / "train_log.jsonl", mode) as log, open(out / "train_episodes.jsonl", mode) as eplog:
        for it in range(start, args.iters):
            t0 = time.time()
            batch = [train[(it * args.batch + k) % len(train)] for k in range(args.batch)]
            runner.rhos_seen = []
            results, episodes = runner.run(batch, sample=True, keep_steps=True)
            compute_targets(episodes, args.n_agents, ppo)
            stats = ppo_update(runner.policy, opt, episodes, ppo, "cpu")
            runner.thr.R = Thresholds.calibrate(runner.rhos_seen)
            row = {"iter": it, "time_s": time.time() - t0, "R_next": runner.thr.R,
                   "mean_return_t1": float(np.mean([s.ret for ep in episodes for s in ep if s.t == 1])),
                   **summarize_results(results, "dala"), **stats,
                   "agent_acc_by_round": [100 * float(np.mean([a["correct"] for r in results
                                                               for a in r["rounds"][t]["agents"]]))
                                          for t in range(args.rounds)]}
            log.write(json.dumps(row) + "\n")
            log.flush()
            for r in results:
                eplog.write(json.dumps({"iter": it, **r}) + "\n")
            eplog.flush()
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
            torch.save({"iter": it, "state_dict": runner.policy.state_dict(), "opt": opt.state_dict(),
                        "R": runner.thr.R, "torch_rng": torch.get_rng_state()}, ckpt)
    torch.save({"state_dict": runner.policy.state_dict(), "R": runner.thr.R, "bid": runner.cfg.bid,
                "cfg": asdict(runner.cfg), "model": args.model}, out / "policy.pt")
    ckpt.unlink(missing_ok=True)
    print(f"saved {out / 'policy.pt'}; LLM calls {llm.calls}, API errors {llm.errors}", flush=True)


# ----------------------------------------------------------------------------- eval

def cmd_eval(args):
    from dala.baselines import run_debate, run_php, run_single
    from dala.data import load_split
    from dala.episode import Thresholds

    methods = args.methods.split(",")
    if args.tag and len(methods) != 1:
        raise SystemExit("--tag names a single-method run (used for ablations)")
    llm = setup(args)
    limit = args.limit if args.limit is not None else EVAL_LIMITS[args.benchmark]
    problems = load_split(args.benchmark, "eval", limit=limit, seed=args.seed)
    max_tokens = MAX_TOKENS.get(args.benchmark, 1024)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for method in methods:
        name = args.tag or method
        out = out_dir / f"{args.benchmark}_{args.info}_{name}.jsonl"
        done = {json.loads(line)["pid"] for line in open(out)} if out.exists() else set()
        todo = [p for p in problems if p.pid not in done]
        print(f"[{name}] {args.benchmark} info={args.info} model={args.model}: {len(problems)} problems, "
              f"{len(todo)} to run", flush=True)
        runner = None
        if method == "dala":
            runner = build_dala(args, llm, args.policy)
            if runner.thr.R is None:  # bid rule differs from training (ablation): calibrate on optimisation set
                calib = load_split(args.benchmark, "train", limit=32, seed=args.seed + 1)
                runner.rhos_seen = []
                runner.run(calib, sample=False, keep_steps=False)
                runner.thr.R = Thresholds.calibrate(runner.rhos_seen)
                print(f"  calibrated R={runner.thr.R:.5f} on {len(calib)} optimisation problems", flush=True)
        with open(out, "a") as f:
            for c in range(0, len(todo), args.chunk):
                chunk = todo[c:c + args.chunk]
                t0 = time.time()
                if method in ("vanilla", "cot", "sc"):
                    res = run_single(llm, chunk, method, max_tokens=max_tokens)
                elif method == "php":
                    res = run_php(llm, chunk, max_tokens=max_tokens)
                elif method == "debate":
                    res = run_debate(llm, chunk, args.n_agents, args.rounds, args.info, max_tokens=max_tokens)
                elif method == "dala":
                    res, _ = runner.run(chunk, sample=False, keep_steps=False)
                else:
                    raise ValueError(method)
                for r in res:
                    r.update(method=method, tag=name, benchmark=args.benchmark, info=args.info, model=args.model)
                    f.write(json.dumps(r) + "\n")
                f.flush()
                print(f"  chunk {c // args.chunk}: {len(chunk)} problems in {time.time() - t0:.0f}s, "
                      f"chunk acc {100 * np.mean([r['correct'] for r in res]):.1f}", flush=True)
        results = [json.loads(line) for line in open(out)]
        summ = {"method": method, "tag": name, "benchmark": args.benchmark, "info": args.info, "model": args.model,
                **summarize_results(results, method)}
        if method == "dala":
            summ.update(R=runner.thr.R, policy=args.policy, dala_cfg=asdict(runner.cfg))
        out.with_suffix(".summary.json").write_text(json.dumps(summ, indent=1))
        print(json.dumps(summ), flush=True)


# ----------------------------------------------------------------------------- summarize

BENCH_ORDER = ["mmlu", "multiarith", "gsm8k", "svamp", "aqua", "humaneval", "math500"]
METHOD_ORDER = ["vanilla", "cot", "sc", "php", "debate", "dala"]
METHOD_NAME = {"vanilla": "Vanilla", "cot": "CoT", "sc": "SC", "php": "PHP", "debate": "LLM-Debate",
               "dala": "DALA (ours)"}
# Accuracy / pass@1 and total token consumption reported in the paper for the gpt-4-1106-preview backbone;
# `summarize` prints re-run results next to these numbers.
PAPER_ACC = {
    "vanilla": [82.14, 93.15, 85.40, 87.18, 70.34, 71.68, 73.72],
    "cot": [82.65, 94.79, 87.17, 88.32, 73.91, 75.52, 75.18],
    "sc": [82.66, 96.88, 87.93, 88.69, 75.08, 77.30, 77.02],
    "php": [83.45, 96.41, 92.45, 90.62, 76.25, 82.96, 79.24],
    "debate": [83.69, 96.27, 90.23, 90.56, 77.52, 83.79, 80.15],
    "dala": [84.32, 97.87, 96.18, 92.33, 80.92, 91.21, 83.42],
}
PAPER_TOKENS = {"mmlu": {"vanilla": 1.5e5, "php": 2.6e6, "debate": 1.5e6, "dala": 3.8e5},
                "gsm8k": {"vanilla": 3.5e6, "php": 2.6e7, "debate": 2.2e7, "dala": 6.2e6}}
PAPER_ABLATION_GSM8K = {"dala": 96.18, "dala_wo_value_learning": 86.35, "dala_wo_value_density": 89.76,
                        "dala_wo_tiered_content": 90.95, "dala_wo_dynamic_budget": 91.30,
                        "dala_wo_cost_penalty": 88.27}


def paired_bootstrap(a: dict, b: dict, n: int = 5000, seed: int = 0) -> tuple[float, float, float]:
    """Accuracy difference a - b (points) on shared problems with a 95% paired-bootstrap interval."""
    pids = sorted(set(a) & set(b))
    d = np.array([float(a[p]) - float(b[p]) for p in pids])
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return 100 * d.mean(), 100 * np.quantile(boots, 0.025), 100 * np.quantile(boots, 0.975)


def cmd_summarize(args):
    res_dir = Path(args.results)
    S = {(r["benchmark"], r["info"], r["tag"]): r
         for r in (json.loads(p.read_text()) for p in sorted(res_dir.glob("*.summary.json")))}

    def correct_map(b, info, tag):
        return {r["pid"]: r["correct"] for r in map(json.loads, open(res_dir / f"{b}_{info}_{tag}.jsonl"))}

    out = ["## Accuracy, full-information setting (rerun / paper)", "",
           "| Method | " + " | ".join(BENCH_ORDER) + " |", "|---" * (len(BENCH_ORDER) + 1) + "|"]
    for m in METHOD_ORDER:
        cells = []
        for k, b in enumerate(BENCH_ORDER):
            r = S.get((b, "full", m))
            cells.append((f"{r['accuracy']:.2f}" if r else "n/a") + f" / {PAPER_ACC[m][k]:.2f}")
        out.append(f"| {METHOD_NAME[m]} | " + " | ".join(cells) + " |")
    out.append("| n (ours) | " + " | ".join(str(S[(b, "full", "dala")]["n"]) if (b, "full", "dala") in S else "-"
                                       for b in BENCH_ORDER) + " |")

    out += ["", "## Token cost, full-information setting", "",
            "| Benchmark | Method | Acc. (%) | Tokens / problem | Total tokens (subset) | x Vanilla | "
            "Broadcast tokens / problem | Paper total tokens | Paper x Vanilla |", "|---" * 9 + "|"]
    for b in BENCH_ORDER:
        van = S.get((b, "full", "vanilla"))
        for m in METHOD_ORDER:
            r = S.get((b, "full", m))
            if not r:
                continue
            ratio = f"{r['tokens_per_problem'] / van['tokens_per_problem']:.1f}" if van else "-"
            comm = f"{r['comm_tokens_per_problem']:.0f}" if "comm_tokens_per_problem" in r else "-"
            pt = PAPER_TOKENS.get(b, {}).get(m)
            pv = PAPER_TOKENS.get(b, {}).get("vanilla")
            out.append(f"| {b} | {METHOD_NAME[m]} | {r['accuracy']:.2f} | {r['tokens_per_problem']:.0f} | "
                       f"{r['total_tokens']:.3g} | {ratio} | {comm} | {f'{pt:.2g}' if pt else '-'} | "
                       f"{f'{pt / pv:.1f}' if pt else '-'} |")

    out += ["", "## DALA vs LLM-Debate (paired bootstrap over identical problems)", "",
            "| Benchmark | Info | DALA run | Acc. DALA | Acc. Debate | Diff. [95% CI] | Tokens/problem DALA vs Debate | "
            "Broadcast tokens/problem DALA vs Debate |", "|---" * 8 + "|"]
    for b in BENCH_ORDER:
        for info in ("full", "distributed"):
            tag = "dala"
            if (b, info, tag) not in S or (b, info, "debate") not in S:
                continue
            d, lo, hi = paired_bootstrap(correct_map(b, info, tag), correct_map(b, info, "debate"))
            x, y = S[(b, info, tag)], S[(b, info, "debate")]
            out.append(f"| {b} | {info} | {tag} | {x['accuracy']:.2f} | {y['accuracy']:.2f} | {d:+.2f} "
                       f"[{lo:+.2f}, {hi:+.2f}] | {x['tokens_per_problem']:.0f} vs {y['tokens_per_problem']:.0f} "
                       f"({100 * (1 - x['tokens_per_problem'] / y['tokens_per_problem']):.0f}% fewer) | "
                       f"{x['comm_tokens_per_problem']:.0f} vs {y['comm_tokens_per_problem']:.0f} |")

    abl = sorted((t for (b, info, t) in S if b == "gsm8k" and info == "full" and t in PAPER_ABLATION_GSM8K),
                 key=list(PAPER_ABLATION_GSM8K).index)
    if len(abl) >= 2:
        out += ["", "## Ablations on GSM8K (full information)", "",
                "| Variant | Acc. (%) | Paper acc. (%) | Tokens / problem | Broadcast tokens / problem |",
                "|---|---|---|---|---|"]
        for t in abl:
            r = S[("gsm8k", "full", t)]
            out.append(f"| {t} | {r['accuracy']:.2f} | {PAPER_ABLATION_GSM8K[t]:.2f} | "
                       f"{r['tokens_per_problem']:.0f} | {r['comm_tokens_per_problem']:.0f} |")

    out += ["", "## DALA communication strategy (share of agent-turns in auction rounds)", "",
            "| Benchmark | Info | Variant | Full | Summary | Keywords | Silence | Win rate | Critic AUC (v vs. "
            "correct) |", "|---" * 9 + "|"]
    for (b, info, t), r in sorted(S.items()):
        if r["method"] == "dala":
            tp = r["tier_final_pct"]
            auc_s = f"{r['critic_auc_correct']:.3f}" if r["critic_auc_correct"] is not None else "-"
            out.append(f"| {b} | {info} | {t} | {tp['full']:.1f} | {tp['summary']:.1f} | {tp['keywords']:.1f} | "
                       f"{tp['silence']:.1f} | {r['win_rate']:.2f} | {auc_s} |")

    out += ["", "## All runs", "", "| Benchmark | Info | Run | n | Acc. (%) | Total tokens | Tokens / problem | "
            "Broadcast tokens / problem | API errors |", "|---" * 9 + "|"]
    for (b, info, t), r in sorted(S.items()):
        comm = f"{r['comm_tokens_per_problem']:.0f}" if "comm_tokens_per_problem" in r else "-"
        out.append(f"| {b} | {info} | {t} | {r['n']} | {r['accuracy']:.2f} | {r['total_tokens']:.3g} | "
                   f"{r['tokens_per_problem']:.0f} | {comm} | {r['api_errors']} |")
    Path(args.out).write_text("\n".join(out) + "\n")
    print("\n".join(out))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("train", "eval"):
        p = sub.add_parser(name)
        p.add_argument("--benchmark", required=True)
        p.add_argument("--info", default="full", choices=["full", "distributed"])
        p.add_argument("--model", default="gpt-4-1106-preview")
        p.add_argument("--concurrency", type=int, default=16)
        p.add_argument("--threads", type=int, default=32, help="CPU threads for the encoder / policy networks")
        p.add_argument("--n-agents", type=int, default=3)
        p.add_argument("--rounds", type=int, default=3)
        p.add_argument("--episode-budget", type=int, default=512)
        p.add_argument("--hard-cap", type=int, default=320)
        p.add_argument("--beta", type=float, default=10.0)
        p.add_argument("--bid", default="density", choices=["density", "raw", "length"])
        p.add_argument("--no-tiers", action="store_true")
        p.add_argument("--static-budget", action="store_true")
        p.add_argument("--seed", type=int, default=0)
    tr = sub.choices["train"]
    tr.add_argument("--out", required=True)
    tr.add_argument("--iters", type=int, default=10)
    tr.add_argument("--batch", type=int, default=32)
    tr.add_argument("--ppo-epochs", type=int, default=4)
    ev = sub.choices["eval"]
    ev.add_argument("--methods", required=True, help="comma list of vanilla,cot,sc,php,debate,dala")
    ev.add_argument("--policy")
    ev.add_argument("--limit", type=int)
    ev.add_argument("--chunk", type=int, default=100)
    ev.add_argument("--tag", default=None)
    ev.add_argument("--out-dir", default="results")
    sm = sub.add_parser("summarize")
    sm.add_argument("--results", default="results")
    sm.add_argument("--out", default="results/summary.md")
    args = ap.parse_args()
    {"train": cmd_train, "eval": cmd_eval, "summarize": cmd_summarize}[args.cmd](args)


if __name__ == "__main__":
    main()
