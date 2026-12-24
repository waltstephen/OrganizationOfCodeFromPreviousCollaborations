# DGA

Open-source training and inference code for *Reinforcement Learning for Diffusion LLMs via
Energy-Based Gibbs Alignment*.

**Diffusion-Gibbs Alignment (DGA)** is a variational reinforcement learning algorithm for masked-diffusion language models. Rather than token-level policy gradients, it learns an energy model $E_\phi$ over whole completions, trained with a Bradley–Terry pairwise ranking loss on verifier-scored rollout groups, and aligns the policy with self-normalized importance sampling (SNIS) weights derived from those energies: a weighted masked-diffusion loss plus a masked full-vocabulary KL trust region against the reference policy. The two steps alternate online — rank fresh rollouts with the current energy, then take the weighted alignment update — giving an energy-guided counterpart to GRPO-style RL for diffusion LLMs.

## What's included

- **Training** — online RL on Countdown with DGA or the diffu-GRPO (d1) baseline, under an equal rollout budget; LoRA adapters on LLaDA-8B-Instruct.
- **Evaluation** — the Countdown test set with greedy decoding, following the d1 evaluation protocol.
- **Configs** — DGA plus ablations: a stronger masked-KL trust region (`dga_lambda1`) and DGA without the energy model (`dga_no_energy`, `dga_no_energy_lambda1`).
- **Baselines** — the untrained base model and a diffu-GRPO (d1) implementation with one-step mean-field per-token log-probs, PPO-clip and k3 KL.

## Data

- **Base model**: `GSAI-ML/LLaDA-8B-Instruct` from the HF hub (bf16).
- **Training prompts**: `Jiayi-Pan/Countdown-Tasks-3to4` from the HF hub, restricted to 3-number problems, shuffled with seed 42, last 500 held out (as in d1).
- **Test set**: `data/countdown_cd3_test.jsonl`, the 256 problems from d1, included here.

## Training

```bash
bash run.sh setup            # create .venv (uv, python 3.12) and install requirements.txt
GPU=0 bash run.sh dga        # DGA: train, then evaluate
GPU=0 bash run.sh diffu_grpo # diffu-GRPO (d1) baseline: train, then evaluate
```

Or call the entry point directly — YAML configs are merged left to right:

```bash
python train.py --config configs/common.yaml configs/dga.yaml
```

Training is online: each round samples a few prompts, K completions per prompt from the current policy, scores them with the Countdown verifier, and runs the method's update. It resumes from a checkpoint if one exists, and saves the final LoRA policy adapter plus a per-round JSON training log under the method's `output_dir` (set in `configs/*.yaml`). `bash run.sh` with no stage argument runs the whole pipeline — base eval, diffu-GRPO train+eval, DGA train+eval — sequentially on one GPU; runtime directories are created as needed.

## Evaluation

```bash
python evaluate.py --name base                        # untrained base model
python evaluate.py --name dga --adapter <output_dir>/final/policy
```

Greedy decoding, generation length 256, 128 diffusion steps, block length 32, batch 8 with left padding — the d1 Countdown protocol. Per-example generations and an accuracy summary are written as JSON under `--out_dir`; an interrupted eval resumes from its partial file.

## Requirements

Python 3.12; torch 2.6.0, transformers 4.49.0, peft 0.15.1, accelerate 1.4.0, datasets 3.3.2, numpy, pyyaml, hf_transfer (see `requirements.txt`). One GPU (bf16) is enough; `bash run.sh setup` creates the virtual environment with `uv`.

## Repo layout

```
dga/llada.py      LLaDA-8B-Instruct loading, LoRA adapters, semi-autoregressive sampler
dga/tasks.py      Countdown prompts, training reward, evaluation parser
dga/methods.py    DGA (energy model, SNIS weights, weighted diffusion alignment) and diffu-GRPO
configs/          YAML configs: common.yaml + one file per method / ablation
train.py          Online RL training loop
evaluate.py       Countdown evaluation (greedy, d1 protocol)
data/             countdown_cd3_test.jsonl (256-problem Countdown test set)
run.sh            Single entry point (setup / base / per-config stages)
```