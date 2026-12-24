"""Online RL for LLaDA-8B-Instruct on Countdown with DGA or diffu-GRPO (equal rollout budget).

Each round: take `prompts_per_round` training prompts, sample K completions per prompt from the current
policy (LLaDA sampler, temperature 0.9, gen 256 / 128 steps / block 32), score them with the d1 countdown
verifier, and hand the groups to the method's `update`. Logs one JSON line per round.
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from dga import tasks
from dga.llada import attach_adapters, completion_mask, generate, load_base_model, load_tokenizer, lora_config
from dga.methods import DGA, DiffuGRPO, Group


def rollout(model, tok, examples, cfg):
    model.eval()
    groups, texts = [], []
    for ex in examples:
        prompt = tasks.train_prompt(tok, ex["nums"], ex["target"])
        ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
        out = generate(model, ids.repeat(cfg["num_generations"], 1), cfg["gen_length"], cfg["diffusion_steps"],
                       cfg["block_length"], temperature=cfg["temperature"])
        comp = out[:, ids.size(1):]
        decoded = tok.batch_decode(comp, skip_special_tokens=True)
        rewards = torch.tensor([tasks.train_reward(t, ex["nums"], ex["target"]) for t in decoded],
                               dtype=torch.float32, device=comp.device)
        groups.append(Group(ids[0], comp, completion_mask(comp, tok.eos_token_id), rewards))
        texts.append(decoded)
    return groups, texts


def trainable_state(model, method):
    return {"lora": {n: p.detach().cpu() for n, p in model.named_parameters() if "lora_" in n},
            "method": method.state()}


def load_trainable_state(model, method, state):
    missing = model.load_state_dict(state["lora"], strict=False)
    assert not missing.unexpected_keys, missing.unexpected_keys
    method.load_state(state["method"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="+", required=True, help="YAML files merged left to right")
    args = ap.parse_args()
    cfg = {}
    for path in args.config:
        cfg.update(yaml.safe_load(Path(path).read_text()))
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg))

    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])

    tok = load_tokenizer()
    base = load_base_model()
    lcfg = lora_config(cfg["lora_r"], cfg["lora_alpha"], cfg["lora_dropout"])
    adapters = {"policy": lcfg}
    if cfg["method"] == "dga" and cfg["energy_source"] == "model":
        adapters["energy"] = lcfg  # E_phi: same backbone, its own LoRA adapter + projection head
    model = attach_adapters(base, adapters)
    method = DiffuGRPO(model, cfg) if cfg["method"] == "diffu_grpo" else DGA(model, cfg, base.config.d_model)

    data = tasks.train_examples(cfg["seed"])
    P = cfg["prompts_per_round"]
    ckpt = out / "checkpoint.pt"
    start = 0
    if ckpt.exists():
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        load_trainable_state(model, method, state)
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        start = state["round"]
        print(f"resumed from round {start}", flush=True)

    log_f = (out / "train_log.jsonl").open("a")
    for rnd in range(start, cfg["num_rounds"]):
        t0 = time.time()
        examples = [data[i] for i in range(rnd * P, (rnd + 1) * P)]
        groups, texts = rollout(model, tok, examples, cfg)
        t_gen = time.time() - t0
        stats = method.update(groups)
        rewards = torch.cat([g.rewards for g in groups])
        rec = {
            "round": rnd + 1,
            "rollouts_seen": (rnd + 1) * P * cfg["num_generations"],
            "optimizer_steps": (rnd + 1) * cfg["num_iterations"],
            "reward_mean": rewards.mean().item(),
            "frac_correct": (rewards >= 1.0).float().mean().item(),
            "zero_std_groups": sum(float(g.rewards.std() < 1e-6) for g in groups) / len(groups),
            "completion_len": torch.cat([g.completion_mask.sum(1) for g in groups]).float().mean().item(),
            **stats,
            "t_gen": t_gen,
            "t_update": time.time() - t0 - t_gen,
            "sample": texts[0][0][:400],
        }
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items() if k != "sample"}),
              flush=True)
        if (rnd + 1) % cfg["save_every"] == 0 or rnd + 1 == cfg["num_rounds"]:
            state = trainable_state(model, method)
            state.update(round=rnd + 1, rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state())
            torch.save(state, ckpt)
    model.save_pretrained(out / "final", selected_adapters=["policy"])
    print("saved", out / "final", flush=True)


if __name__ == "__main__":
    main()
