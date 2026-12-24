# DALA

This repo replicates the experiments from *Cost-Effective Communication: An Auction-based
Method for Language Agent Interaction*.

**DALA** (Dynamic Auction-based Language Agent) is a team of LLM agents that solve a problem together by
communicating through a budget-constrained auction. Each agent proposes a candidate message and bids for bandwidth
with its value density — the predicted value of the message per token — and a combinatorial VCG auction broadcasts
the winning messages under a per-problem token budget, while agents whose value density falls below a calibrated
threshold choose strategic silence. Message content is tiered (full / summary / keywords) to fit the budget, and the
annotated-prompt actor together with message-conditioned value critics is trained with MAPPO on real LLM rollouts,
trading task progress against communication cost.

## What's included

- **DALA**: per-word importance annotation of the problem text, value-density bidding, tiered message content,
  budget-constrained combinatorial VCG auction (exact knapsack winner determination + externality payments),
  dynamic per-round budgets, and MAPPO training of the actor and critics.
- **Baselines**: Vanilla, CoT, Self-Consistency (SC), PHP (progressive-hint prompting) and LLM-Debate, all run with
  the same LLM backbone as DALA.
- **Benchmarks**: MMLU, MultiArith, GSM8K, SVAMP, AQuA-RAT, HumanEval and MATH-500, in both the full-information
  and the distributed-information settings (essential information split among agents).
- **Analysis**: per-problem accuracy, token accounting (total and broadcast), paired-bootstrap comparisons,
  communication-strategy statistics and component ablations.

## Data

All benchmarks are real HuggingFace datasets, downloaded automatically on first use by `dala/data.py`:

| Benchmark | Dataset | Split usage |
|---|---|---|
| GSM8K | `openai/gsm8k` | train → optimisation set, test → evaluation |
| MMLU | `cais/mmlu` | validation → optimisation set, test (stratified) → evaluation |
| MultiArith | `ChilleD/MultiArith` | train / test |
| SVAMP | `ChilleD/SVAMP` | train / test |
| AQuA-RAT | `deepmind/aqua_rat` | train / test |
| MATH-500 | `HuggingFaceH4/MATH-500` | 2% optimisation / 98% evaluation |
| HumanEval | `openai/openai_humaneval` | 2% optimisation / 98% evaluation; pass@1 by executing the unit tests |

The frozen text encoder (`BAAI/bge-small-en-v1.5`) is downloaded from the HuggingFace hub on first use. Datasets and
the encoder are cached under `HF_HOME` (defaults to `.hf/` in the repo root).

## Training

`main.py train` runs MAPPO on real LLM rollouts and saves the actor/critic policy:

```bash
python main.py train --benchmark gsm8k --info full --out <output-dir>
```

The optimisation set is the benchmark's train split (or its 2% split for MATH-500 and HumanEval). Thresholds are
calibrated on the optimisation set after every iteration; a checkpoint is written after each iteration so an
interrupted run resumes where it left off.

`run.sh` is the single entry point for the full pipeline — baselines, DALA training and evaluation on all seven
benchmarks, the distributed-information runs on GSM8K and MMLU, and the GSM8K ablations:

```bash
bash run.sh                      # everything, sequentially
bash run.sh gsm8k humaneval      # only these benchmarks
CONCURRENCY=8 bash run.sh svamp  # fewer parallel API requests
```

The LLM backbone defaults to `gpt-4-1106-preview`, the model behind the paper's numbers; `MODEL=<model>`
points the pipeline at any other chat model.

## Evaluation

```bash
python main.py eval --benchmark gsm8k --info full --methods vanilla,cot,sc,php,debate,dala --policy <output-dir>/policy.pt
python main.py summarize
```

`--methods` is a comma list of `vanilla,cot,sc,php,debate,dala`; `--info` is `full` or `distributed`; `--tag` names
a single-method run (used for the ablations). Evaluations resume per problem, and `summarize` aggregates the
per-problem records into a markdown report with accuracy, token cost, DALA-vs-Debate bootstrap intervals, ablations
and communication-strategy tables.

## Requirements

- Python 3.12 and the packages in `requirements.txt`:

  ```bash
  python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
  ```

- An OpenAI-compatible chat endpoint. `dala/llm.py` reads `LLMPROXY_BASE_URL` and `LLMPROXY_API_KEY` from the
  environment (falling back to `~/.llmproxy.env`); every agent turn is a real chat-completion call and token
  usage is taken from the API's `usage` field. Credentials are never written to disk or logged.
- Everything runs on CPU: `main.py` masks the GPUs, and the frozen encoder and the small actor/critic networks need
  no GPU.

## Repo layout

```
dala/
  auction.py       budget-constrained combinatorial VCG auction (winner determination, payments, budgets)
  baselines.py     Vanilla / CoT / SC / PHP / LLM-Debate baselines
  data.py          benchmark loading, information distribution, answer checking
  episode.py       DALA episodes: annotation, bids, tiered content, auction, broadcast
  llm.py           OpenAI-compatible chat backend with token accounting
  mappo.py         MAPPO training of the actor and critics
  networks.py      frozen text encoder, actor, state and message-conditioned critics
  prompts.py       prompt templates for all methods
main.py            train / eval / summarize entry point
run.sh             full experiment pipeline
requirements.txt
```
