"""Train and evaluate CCG (or the RoBERTa baseline) on one dataset.

CCG training proceeds in two phases:
  epochs 1..warmup  (graph learning): single player, Neural SEM over all pairs j != i,
                    objective L_base + L_rare + L_causal;
  after warm-up     : causal graph G from Psi*w (top-K / percentile edges), causal subgraph partition into
                    N players, causal masks M_k (static for the rest of training);
  remaining epochs  : L_base + L_rare + L_causal - sum_k C_k(x) + L_inv + L_xenv.
Model selection: best validation mAP (CCG: among post-warm-up epochs), early-stopping patience 5.
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from .augment import SynonymReplacer, make_counterfactual
from .data import Collator, TextDataset, load_meta
from .graph import (build_edges, connected_within, cooccurrence_prior, ideal_weights, partition_labels, player_masks,
                    psi_matrix, rare_label_mask, semantic_prior)
from .losses import causal_graph_loss, curiosity_reward, invariance_loss, weighted_bce
from .metrics import evaluate
from .model import CCGModel, RobertaClassifier

ABLATIONS = ("none", "no_cgm", "no_ccr", "no_cil", "no_mpd", "no_rle")


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--method", choices=("ccg", "roberta"), default="ccg")
    ap.add_argument("--ablation", choices=ABLATIONS, default="none")
    ap.add_argument("--model", default="roberta-base")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    # optimisation
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--lr_enc", type=float, default=2e-5)
    ap.add_argument("--lr_other", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--lr_warmup", type=float, default=0.06, help="fraction of steps with linear LR warm-up")
    ap.add_argument("--max_steps_per_epoch", type=int, default=0, help="0 = full epochs")
    # CCG components
    ap.add_argument("--players", type=int, default=5)
    ap.add_argument("--warmup_epochs", type=int, default=5, help="graph-learning warm-up before partitioning")
    ap.add_argument("--gamma", type=float, default=0.5, help="co-occurrence vs semantic balance of w~")
    ap.add_argument("--eta", type=float, default=1.5, help="rare edge enhancement factor")
    ap.add_argument("--lam", type=float, default=0.1, help="self-loop (l0) suppression coefficient")
    ap.add_argument("--rare_frac", type=float, default=0.3, help="L_rare = bottom fraction of labels by frequency")
    ap.add_argument("--topk", type=int, default=3, help="top-K outgoing edges per label")
    ap.add_argument("--edge_pct", type=float, default=0.9, help="percentile of positive weights for extra edges")
    ap.add_argument("--beta", type=float, nargs=2, default=(1.0, 0.2), help="diversity coeff, linearly annealed")
    ap.add_argument("--gamma_r", type=float, nargs=2, default=(0.2, 1.0), help="CF coeff, linearly annealed")
    ap.add_argument("--envs", default="syn,bt_de,bt_fr", help="M augmented environments for L_inv")
    ap.add_argument("--sem_hidden", type=int, default=256)
    return ap.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def param_groups(model, lr_enc, lr_other, wd):
    groups = {}
    for name, p in model.named_parameters():
        enc = name.startswith("encoder.")
        decay = p.ndim >= 2 and name != "w"
        groups.setdefault((enc, decay), []).append(p)
    return [{"params": ps, "lr": lr_enc if enc else lr_other, "weight_decay": wd if decay else 0.0}
            for (enc, decay), ps in groups.items()]


@torch.no_grad()
def predict(model, loader, dev):
    model.eval()
    out = []
    for b in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(b["x"]["input_ids"].to(dev), b["x"]["attention_mask"].to(dev))
        out.append(torch.sigmoid(logits.float()).cpu())
    model.train()
    return torch.cat(out).numpy()


def pad_cat(tensors, pad_value):
    T = max(t.shape[1] for t in tensors)
    return torch.cat([F.pad(t, (0, T - t.shape[1]), value=pad_value) for t in tensors])


def main():
    args = parse()
    set_seed(args.seed)
    dev = torch.device("cuda")
    meta = load_meta(args.dataset)
    L, single = len(meta["labels"]), meta["single_label"]
    is_ccg = args.method == "ccg"
    abl = args.ablation if is_ccg else "none"
    use_sem, use_ccr = is_ccg and abl != "no_cgm", is_ccg and abl != "no_ccr"
    use_cil, use_rle = is_ccg and abl != "no_cil", is_ccg and abl != "no_rle"
    n_players = 1 if abl == "no_mpd" else args.players
    tag = args.method if not is_ccg else ("ccg" if abl == "none" else f"ccg_{abl}")
    out = Path(args.out or f"runs/{args.dataset}/{tag}_s{args.seed}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=1))
    log_f = open(out / "log.jsonl", "w")

    def log(rec):
        print(json.dumps(rec), flush=True)
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()

    tok = AutoTokenizer.from_pretrained(args.model)
    envs = args.envs.split(",") if use_cil else []
    synonym = None
    if "syn" in envs:
        protected = {w for d in meta["descriptions"] for w in d.replace(",", " ").split()}
        synonym = SynonymReplacer(protected)
    train_ds = TextDataset(args.dataset, "train", L, envs, synonym, args.seed)
    val_ds, test_ds = TextDataset(args.dataset, "val", L), TextDataset(args.dataset, "test", L)
    coll = Collator(tok, args.max_len)
    eval_loader = lambda ds: DataLoader(ds, batch_size=128, collate_fn=coll, num_workers=4)
    Ytr = train_ds.Y
    freq = Ytr.mean(0)
    rare = rare_label_mask(freq, args.rare_frac)
    rare_idx = torch.as_tensor(np.where(rare)[0], device=dev)
    if use_rle:  # alpha(l) ~ freq(l)^-1/4, normalised to mean 1
        alpha = freq ** -0.25
        alpha = alpha / alpha.mean()
    else:
        alpha = np.ones(L)
    alpha_t = torch.as_tensor(alpha, dtype=torch.float32, device=dev)
    freq_t = torch.as_tensor(freq, dtype=torch.float32, device=dev)

    if is_ccg:
        sem_path = Path("data/processed") / args.dataset / "f_semantic.npy"
        if not sem_path.exists():
            np.save(sem_path, semantic_prior(meta["descriptions"]))
        f_sem = np.load(sem_path)
        f_co = cooccurrence_prior(Ytr)
        w_tilde = ideal_weights(f_co, f_sem, args.gamma)
        psi = psi_matrix(rare, args.eta if use_rle else 1.0)
        w_init = w_tilde + np.random.RandomState(args.seed).normal(0, 0.01, w_tilde.shape)
        model = CCGModel(args.model, L, n_players, w_init, psi, sem_hidden=args.sem_hidden, use_sem=use_sem)
        w_tilde_t = torch.as_tensor(w_tilde, dtype=torch.float32, device=dev)
        psi_t = torch.as_tensor(psi, dtype=torch.float32, device=dev)
    else:
        model = RobertaClassifier(args.model, L)
    model.to(dev).train()
    n_params = sum(p.numel() for p in model.parameters())
    log({"event": "setup", "dataset": args.dataset, "method": tag, "L": L, "n_train": len(train_ds),
         "n_val": len(val_ds), "n_test": len(test_ds), "params": n_params, "rare_labels": np.where(rare)[0].tolist(),
         "envs": envs})

    steps_per_epoch = math.ceil(len(train_ds) / args.bs)
    if args.max_steps_per_epoch:
        steps_per_epoch = min(steps_per_epoch, args.max_steps_per_epoch)
    total_steps = steps_per_epoch * args.epochs
    opt = torch.optim.AdamW(param_groups(model, args.lr_enc, args.lr_other, args.wd))
    sched = get_linear_schedule_with_warmup(opt, int(args.lr_warmup * total_steps), total_steps)
    warm = args.warmup_epochs if is_ccg else 0
    phase2_steps = steps_per_epoch * (args.epochs - warm)
    special_ids = sorted(set(tok.all_special_ids))
    val_loader = eval_loader(val_ds)

    best, best_state, best_epoch, bad, step = -1.0, None, 0, 0, 0
    for epoch in range(1, args.epochs + 1):
        phase2 = is_ccg and epoch > warm
        if is_ccg and epoch == warm + 1:
            if use_sem:
                with torch.no_grad():
                    w_eff = model.effective_w().cpu().numpy()
                E = build_edges(w_eff, args.topk, args.edge_pct)
                owner = partition_labels(E, w_eff, n_players, seed=args.seed)
            else:  # w/o causal graph modelling: no graph, labels split into N random balanced groups
                E = np.zeros((L, L), bool)
                owner = np.random.RandomState(args.seed).permutation(np.arange(L) % n_players)
            model.activate_players(owner, player_masks(E, owner, n_players))
            np.savez(out / "graph.npz", E=E, owner=owner, w_tilde=w_tilde,
                     **({"w": model.w.detach().cpu().numpy(), "w_eff": w_eff} if use_sem else {}))
            sizes = np.bincount(owner, minlength=n_players).tolist()
            log({"event": "graph", "epoch": epoch, "n_edges": int(E.sum()), "player_sizes": sizes,
                 "rare_edges": int((E & (rare[:, None] | rare[None, :])).sum()),
                 "within_player_edges": int(model.masks.sum().item()),
                 "components_per_player": connected_within(E, owner),
                 "players": [[meta["labels"][i] for i in np.where(owner == k)[0]] for k in range(n_players)]})
        train_ds.set_epoch(epoch)
        train_ds.use_views = phase2 and use_cil
        loader = DataLoader(train_ds, batch_size=args.bs, shuffle=True, collate_fn=coll, num_workers=6,
                            generator=torch.Generator().manual_seed(args.seed * 1000 + epoch), drop_last=False)
        t0, agg = time.time(), {}
        for it, batch in enumerate(loader):
            if it >= steps_per_epoch:
                break
            ids = batch["x"]["input_ids"].to(dev)
            att = batch["x"]["attention_mask"].to(dev)
            y = batch["y"].to(dev)
            B = ids.shape[0]
            logs = {}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if not is_ccg:
                    loss = weighted_bce(model(ids, att), y)
                    logs["l_base"] = loss.item()
                else:
                    emb = None
                    if phase2 and use_ccr:
                        emb = model.encoder.embed(ids)
                        x = model.encoder(att, inputs_embeds=emb)
                    else:
                        x = model.encoder(att, input_ids=ids)
                    feats, logits = model.player_logits(x)
                    final = model.final_logits(logits)
                    l_base = weighted_bce(final, y, alpha_t)
                    loss = l_base
                    logs["l_base"] = l_base.item()
                    if use_rle:
                        l_rare = weighted_bce(final[:, rare_idx], y[:, rare_idx], alpha_t[rare_idx])
                        loss = loss + l_rare
                        logs["l_rare"] = l_rare.item()
                    if use_sem:
                        l_causal, fit, l0 = causal_graph_loss(model.w.float(), w_tilde_t, psi_t, args.lam)
                        loss = loss + l_causal
                        logs.update(l_causal_fit=fit.item(), l_causal_l0=l0.item())
                    if phase2:
                        t = min(1.0, (step - steps_per_epoch * warm) / max(1, phase2_steps))
                        beta = args.beta[0] + (args.beta[1] - args.beta[0]) * t
                        gamma_r = args.gamma_r[0] + (args.gamma_r[1] - args.gamma_r[0]) * t
                        extra_ids, extra_att = [], []
                        if use_ccr:
                            g, = torch.autograd.grad(l_base, emb, retain_graph=True)
                            sal = (g.float() * emb.detach().float()).sum(-1).abs()
                            extra_ids.append(make_counterfactual(ids, att, sal, special_ids, tok.mask_token_id,
                                                                 len(tok)))
                            extra_att.append(att)
                        if use_cil:
                            extra_ids.append(batch["views"]["input_ids"].to(dev))
                            extra_att.append(batch["views"]["attention_mask"].to(dev))
                        x2 = model.encoder(pad_cat(extra_att, 0), input_ids=pad_cat(extra_ids, tok.pad_token_id))
                        feats2, logits2 = model.player_logits(x2)
                        off = 0
                        if use_ccr:
                            R, rlogs = curiosity_reward(torch.sigmoid(logits.float()),
                                                        torch.sigmoid(logits2[:, :B].float()), y, model.owner,
                                                        freq_t, beta, gamma_r)
                            loss = loss - R
                            logs.update(rlogs, reward=R.item(), beta=beta, gamma_r=gamma_r)
                            off = B
                        if use_cil:
                            M = len(envs)
                            fv = feats2[:, off:].float()
                            fv = fv.view(fv.shape[0], M, B, -1).transpose(0, 1)  # (M, N, B, d)
                            l_inv = invariance_loss(fv)
                            l_xenv = weighted_bce(model.final_logits(logits2[:, off:]), y.repeat(M, 1))
                            loss = loss + l_inv + l_xenv
                            logs.update(l_inv=l_inv.item(), l_xenv=l_xenv.item())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            opt.step()
            sched.step()
            step += 1
            logs["loss"] = loss.item()
            for k, v in logs.items():
                agg[k] = agg.get(k, 0.0) + v
            if (it + 1) % 100 == 0:
                print(f"ep {epoch} it {it + 1}/{steps_per_epoch} " +
                      " ".join(f"{k}={v / (it + 1):.4f}" for k, v in agg.items()) +
                      f" {time.time() - t0:.0f}s", flush=True)
        n_it = min(len(loader), steps_per_epoch)
        val = evaluate(predict(model, val_loader, dev), val_ds.Y, freq, single)
        rec = {"event": "epoch", "epoch": epoch, "phase": 2 if phase2 else 1, "time_s": round(time.time() - t0, 1),
               "train": {k: v / n_it for k, v in agg.items()},
               "val": {k: v for k, v in val.items() if not k.startswith("per_label")}}
        if is_ccg and use_sem:
            rec["diag_nonzero"] = int((model.w.detach().diagonal().abs() > 1e-3).sum().item())
        log(rec)
        if is_ccg and not phase2:
            continue
        if val["mAP"] > best:
            best, best_epoch, bad = val["mAP"], epoch, 0
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                log({"event": "early_stop", "epoch": epoch, "best_epoch": best_epoch})
                break

    model.load_state_dict(best_state)
    probs = predict(model, eval_loader(test_ds), dev)
    np.save(out / "test_probs.npy", probs)
    test = evaluate(probs, test_ds.Y, freq, single)
    res = {"dataset": args.dataset, "method": tag, "seed": args.seed, "best_epoch": best_epoch, "val_mAP": best,
           "test": test, "label_names": meta["labels"], "train_freq": freq.tolist()}
    (out / "results.json").write_text(json.dumps(res, indent=1))
    log({"event": "test", "best_epoch": best_epoch, **{k: v for k, v in test.items() if not k.startswith("per_label")}})


if __name__ == "__main__":
    main()
