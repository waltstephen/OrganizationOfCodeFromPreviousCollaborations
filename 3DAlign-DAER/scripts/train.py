"""Two-phase training of 3DAlign-DAER on Text2Shape.

Phase 1 (contrastive pre-training): L_bidirectional with the initial HAF attention A_initial.
Phase 2 (MCTS-guided optimisation, --mcts 1): every k steps the DAP runs an MCTS search from
A_initial of the current batch and the selected modulation gives A_optimized, which
is used to compute L_bidirectional (gradients flow through the logits, not through the search)
until the next search.  With --mcts 0 phase 2 keeps A_initial (the "w/o MCTS" ablation) with
identical data order, optimiser and schedule.  --arch global
trains the same-data two-tower reference (daer/global_heads.py) with the same recipe.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch

from daer.dap import ActionLibrary, AttentionMCTS
from daer.features import load_features, score_matrix
from daer.global_heads import GlobalHeads
from daer.haf import HAF, bidirectional_infonce
from daer.metrics import text2shape_table


def retrieval_score(scores: torch.Tensor) -> torch.Tensor:
    """Weighted Recall@K + mAP of a P x P probe score matrix (diagonal = positives), both directions."""
    out = []
    for s in (scores, scores.t()):
        rank = (s > s.diagonal()[:, None]).sum(1).float() + 1
        w_recall = 0.5 * (rank <= 1).float().mean() + 0.3 * (rank <= 5).float().mean() + 0.2 * (rank <= 10).float().mean()
        out.append(0.5 * w_recall + 0.5 * (1.0 / rank).mean())
    return sum(out) / 2


@torch.no_grad()
def make_reward_fn(model: HAF, batch, probe, alpha: float):
    """R_total(bias) = alpha * relative InfoNCE decrease on the batch + (1-alpha) * probe retrieval gain.
    The batch/probe attention logits are computed once and cached as exp(L - max) (HAF.exp_logits), so
    each MCTS state is evaluated by re-weighting with exp(bias) (exactly softmax(L + bias))."""
    ts, ss = batch
    pts, pss = probe
    with torch.autocast("cuda", dtype=torch.bfloat16):
        e_b = model.exp_logits(model.attention_logits(ts, ss))
        e_p = model.exp_logits(model.attention_logits(pts, pss))

    def evaluate(exp_bias):
        loss = bidirectional_infonce(model.scores_from_exp(e_b, ts, ss, exp_bias), model.logit_scale)
        ret = retrieval_score(model.scores_from_exp(e_p, pts, pss, exp_bias))
        return loss.item(), ret.item()

    loss0, ret0 = evaluate(None)

    def reward(bias):
        with torch.no_grad():
            loss, ret = evaluate(bias.exp())
        return alpha * (loss0 - loss) / loss0 + (1 - alpha) * (ret - ret0)

    return reward


def lr_lambda(warmup: int, total: int):
    def f(step):
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat_dir", default="features/text2shape")
    ap.add_argument("--out", required=True)
    ap.add_argument("--arch", choices=["haf", "global"], default="haf")
    ap.add_argument("--mcts", type=int, default=1)
    ap.add_argument("--phase1_steps", type=int, default=3000)
    ap.add_argument("--phase2_steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    # DAP / MCTS
    ap.add_argument("--k", type=int, default=10, help="MCTS search every k phase-2 steps")
    ap.add_argument("--budget", type=int, default=100)
    ap.add_argument("--c", type=float, default=1.5)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--rollout_depth", type=int, default=5)
    ap.add_argument("--coverage", type=float, default=0.1)
    ap.add_argument("--delta", type=float, default=1.0)
    ap.add_argument("--n_masks", type=int, default=16)
    ap.add_argument("--probe", type=int, default=128, help="#held-out val pairs for R_external")
    a = ap.parse_args()
    assert not (a.arch == "global" and a.mcts), "the DAP modulates HAF attention; use --mcts 0 with --arch global"
    os.makedirs(a.out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(a.out, "args.json"), "w"), indent=1)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True

    train = load_features(a.feat_dir, "train", dev)
    val = load_features(a.feat_dir, "val", dev)
    n_shapes = len(train.shape_ids)
    caps_of_shape = [[] for _ in range(n_shapes)]
    for c, s in enumerate(train.caption_shape.tolist()):
        caps_of_shape[s].append(c)

    # fixed held-out probe for the external reward: one caption for each of `probe` val shapes
    probe_shapes = rng.choice(len(val.shape_ids), a.probe, replace=False)
    first_cap = {}
    for c, s in enumerate(val.caption_shape.tolist()):
        first_cap.setdefault(s, c)
    probe_caps = torch.tensor([first_cap[s] for s in probe_shapes], device=dev)
    probe_t = int(val.text_len[probe_caps].max())

    model = (HAF() if a.arch == "haf" else GlobalHeads()).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.98), weight_decay=a.wd)
    total = a.phase1_steps + a.phase2_steps
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(a.warmup, total))

    if a.mcts:
        t_max = max(train.text_tokens.shape[1], val.text_tokens.shape[1])
        lib = ActionLibrary(a.n_masks, t_max, train.shape_tokens.shape[1], a.coverage, a.delta, dev, a.seed)
        mcts = AttentionMCTS(lib, a.budget, a.c, 1e-6, a.rollout_depth, max_depth=a.rollout_depth, seed=a.seed)
    bias, action = None, None
    log = open(os.path.join(a.out, "train_log.jsonl"), "a")
    perm, pos = rng.permutation(n_shapes), 0
    best, t0, mcts_time = -1.0, time.time(), 0.0
    for step in range(total):
        if pos + a.batch > n_shapes:
            perm, pos = rng.permutation(n_shapes), 0
        shapes = perm[pos:pos + a.batch]
        pos += a.batch
        caps = torch.tensor([caps_of_shape[s][rng.integers(len(caps_of_shape[s]))] for s in shapes], device=dev)
        shapes = torch.from_numpy(shapes).to(dev)
        t = int(train.text_len[caps].max())
        phase2 = step >= a.phase1_steps
        model.train()
        info = {}
        if a.mcts and phase2 and (step - a.phase1_steps) % a.k == 0:
            ts0 = time.time()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                probe = (model.text_side(val.text_tokens[probe_caps, :probe_t], val.text_len[probe_caps]),
                         model.shape_side(val.shape_tokens[torch.from_numpy(probe_shapes).to(dev)]))
                batch_nograd = (model.text_side(train.text_tokens[caps, :t], train.text_len[caps]),
                                model.shape_side(train.shape_tokens[shapes]))
            reward_fn = make_reward_fn(model, batch_nograd, probe, a.alpha)
            action, info = mcts.search(reward_fn)
            bias = lib.bias((action,))
            del reward_fn, probe, batch_nograd
            mcts_time += time.time() - ts0
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if a.arch == "global":
                eot = train.text_tokens[caps, train.text_len[caps] - 1]
                scores = model.embed_text(eot) @ model.embed_shape(train.shape_tokens[shapes, 0]).t()
            else:
                ts = model.text_side(train.text_tokens[caps, :t], train.text_len[caps])
                ss = model.shape_side(train.shape_tokens[shapes])
                scores = model.pair_scores(ts, ss, bias if phase2 else None)
            loss = bidirectional_infonce(scores, model.logit_scale)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 50 == 0 or info:
            rec = {"step": step, "phase": 2 if phase2 else 1, "loss": loss.item(),
                   "temp": 1 / model.logit_scale.exp().item(), "lr": sched.get_last_lr()[0],
                   "elapsed_s": time.time() - t0, "mcts_s": mcts_time}
            if info:
                rec.update({"mcts_action": action, **info})
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if step % 50 == 0:
                print(rec, flush=True)
        if (step + 1) % a.eval_every == 0 or step + 1 == total:
            model.eval()
            res = {"step": step + 1, "val": text2shape_table(score_matrix(model, val), val.caption_shape)}
            if bias is not None:
                res["val_with_dap_bias"] = text2shape_table(score_matrix(model, val, bias), val.caption_shape)
            sel = res["val"]["T2S_RR@1"] + res["val"]["S2T_RR@1"]
            res["selected"] = sel > best
            log.write(json.dumps(res) + "\n")
            log.flush()
            print(res, flush=True)
            if sel > best:
                best = sel
                torch.save({"model": model.state_dict(), "dap_action": action,
                            "dap_bias": None if bias is None else bias.cpu(), "step": step + 1, "args": vars(a)},
                           os.path.join(a.out, "best.pt"))
    torch.save({"model": model.state_dict(), "dap_action": action,
                "dap_bias": None if bias is None else bias.cpu(), "step": total, "args": vars(a)},
               os.path.join(a.out, "last.pt"))
    print(f"done in {time.time() - t0:.0f}s (mcts {mcts_time:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
