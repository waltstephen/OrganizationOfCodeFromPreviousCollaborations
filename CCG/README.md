# CCG

Inference and training code for *CCG: Rare-Label Prediction via Neural SEM–Driven Causal
Game*, with the RoBERTa and TextING baselines.

CCG casts multi-label classification as a cooperative game over the label set. A Neural structural causal
model learns pairwise label causal strengths over a learned label causal graph; the graph is partitioned into
players, each owning a subset of labels and predicting them through its own causal feature encoder, while a
rare-label enhancement factor amplifies edges touching rare labels. Training combines a rare-label-weighted
classification loss, a causal graph objective, a counterfactual curiosity reward (rare-label accuracy,
inter-player diversity, and counterfactual consistency), and a causal invariance loss over augmented
environments built from synonym replacement and back-translation.

## What's included

- CCG training and evaluation (`ccg/train.py --method ccg`), with component ablations
  (`--ablation no_cgm / no_ccr / no_cil / no_mpd / no_rle`).
- Baselines: fine-tuned RoBERTa (`ccg/train.py --method roberta`) and a PyTorch port of TextING
  (`ccg/texting.py`).
- Data preparation (`ccg/prepare_data.py`) and back-translation of the training views (`ccg/backtranslate.py`).
- Metrics: mAP, micro/macro-F1, and Rare-Label F1 @ p% (`ccg/metrics.py`).

## Data

Four rare-label benchmarks, all downloaded and converted to a common JSONL layout by `ccg/prepare_data.py`
(under `data/processed/<name>/`: `train.jsonl`, `val.jsonl`, `test.jsonl`, `meta.json`):

| dataset | source | labels |
|---|---|---|
| 20 Newsgroups | `sklearn.datasets.fetch_20newsgroups` ("bydate" split) | 20, single-label |
| Reuters-21578 | ModApte split (NLTK copy), 90 classes | 90, multi-label |
| OHSUMED | first-20000-docs collection, 23 MeSH disease categories | 23, multi-label |
| DBpedia-14 | HuggingFace `fancyzhx/dbpedia_14`, long-tailed 1/10-scale subsample | 14, single-label |

Validation sets are a random 10% of the official training split (a 15% profile-matched sample for the
long-tailed DBpedia subsample). `ccg/backtranslate.py` additionally builds the back-translated training
views (EN→DE→EN, EN→FR→EN) used by the invariance loss; the synonym-replacement view is generated on the fly.

## Training

```bash
bash run.sh                # all stages: setup, data, bt, main, texting, ablation
bash run.sh data bt main   # any subset of stages
SEEDS="42 43 44" bash run.sh main   # more seeds for the main matrix
```

`bash run.sh setup` creates `.venv` and installs `requirements.txt`. A single run:

```bash
.venv/bin/python -m ccg.train --dataset reuters --method ccg --seed 42
```

Each run writes to `runs/<dataset>/<method>_s<seed>/`: `args.json`, `log.jsonl` (per-epoch train losses,
reward terms, and validation metrics), `results.json` (test metrics at the best-validation-mAP checkpoint),
`test_probs.npy`, and for CCG `graph.npz` (learned causal strengths, edge set, player assignment).

## Evaluation

`ccg/metrics.py` reports mAP (mean over labels of average precision), micro/macro-F1, and Rare-Label F1 @ p%
for p = 20/30/40/50 (macro-F1 over the labels with the lowest training frequency). Decision rule, identical
for all methods: sigmoid ≥ 0.5 for multi-label datasets, top-1 for single-label ones.

## Requirements

Python 3.12 and a CUDA GPU. Pinned dependencies in `requirements.txt` (PyTorch 2.6.0 + cu124,
transformers 4.57, sentence-transformers, NLTK, scikit-learn, ...). RoBERTa-base, MarianMT, and
all-mpnet-base-v2 weights are fetched from the HuggingFace hub on first use.

## Repo layout

```
ccg/
  train.py          CCG + RoBERTa training/evaluation entry point (ablations via --ablation)
  prepare_data.py   downloads and converts the four benchmarks
  backtranslate.py  back-translated environment views for the invariance loss
  augment.py        synonym-replacement augmentation + counterfactual token interventions
  model.py          CCG model (Neural SEM, players) and the RoBERTa baseline
  graph.py          label causal-graph utilities (priors, edge set, partitioning, masks)
  losses.py         training objectives (weighted CE, causal graph, curiosity reward, invariance)
  metrics.py        mAP / F1 / Rare-Label F1 evaluation
  data.py           dataset loading and batching
  texting.py        TextING baseline
run.sh              single entry point for all stages
requirements.txt    pinned dependencies
```
