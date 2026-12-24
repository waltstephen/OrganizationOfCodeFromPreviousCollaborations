# 3DAlign-DAER

Training code for *3DAlign-DAER: Dynamic Attention Policy and Efficient Retrieval Strategy
for Fine-grained 3D-Text Alignment at Scale*.

3DAlign-DAER aligns 3D shapes and text captions at the token level through Hierarchical
Attention Fusion (HAF): Q/K/V projections over the Uni3D-g token features of a caption and a
shape define a token-to-point attention matrix, whose attention- and mean-pooled aggregates pass
through 2-layer MLP heads to caption/shape embeddings trained with a bidirectional InfoNCE loss
and learnable temperature. The Dynamic Attention Policy (DAP) optimises the attention matrix in a
second training phase with MCTS over positional attention-mask modulations, guided by a hybrid
reward (relative InfoNCE decrease on the training batch plus weighted Recall@K/mAP gain on a
held-out validation probe). At inference, the Efficient Retrieval Strategy (ERS) prunes the
gallery with a multi-level k-means index and a UCT-Lite descent, scoring only a small fraction of
the gallery with the full pair-wise HAF model.

## What's included

* **Training** — two-phase training of the HAF model with and without DAP/MCTS optimisation,
  plus a same-data global two-tower reference (`daer/global_heads.py`) that isolates what
  token-to-point attention adds.
* **Evaluation** — Text2Shape test-set evaluation (S2T/T2S RR@1, RR@5, NDCG@5, RR@10, MRR),
  ERS configuration tuning on the validation split, a larger-gallery text→3D retrieval
  benchmark, and ANN baselines (FAISS-IVF / FAISS-HNSW / DiskANN) on Uni3D-g embeddings.
* **Data pipeline** — Text2Shape download, voxel-axis calibration, and frozen Uni3D-g feature
  extraction.

## Data

Text2Shape (Chen et al., 2018) is public. `bash scripts/download_data.sh` fetches the official
pre-processed caption splits (train 59,777 / val 7,435 / test 7,452 captions) and the official
colored 128³ surface voxelisations from text2shape.stanford.edu, and the pre-trained Uni3D-g
(`BAAI/Uni3D`) and EVA02-E-14-plus text-tower checkpoints from the Hugging Face Hub.

The voxel axis convention is chosen on the validation split against the frozen Uni3D-g model
(`scripts/calibrate_orientation.py` → `data/orientation.json`). `features/` is a regenerable
cache: `scripts/extract_features.py` samples 10,000 colored points per shape from the occupied
surface voxels and caches the frozen Uni3D-g token features (513 point tokens / caption tokens,
1024-d) for every split.

## Training

```bash
export PYTHONPATH=$PWD
python scripts/train.py --out runs/daer_s0 --mcts 1 --seed 0        # full 3DAlign-DAER
python scripts/train.py --out runs/haf_no_mcts_s0 --mcts 0 --seed 0 # w/o MCTS ablation
python scripts/train.py --out runs/global_s0 --arch global --mcts 0 # global two-tower reference
```

Phase 1 is contrastive pre-training with the initial attention; phase 2 runs the DAP every
`--k` steps (MCTS budget 100, `c = 1.5`, rollout depth 5, hybrid reward with `--alpha`).
AdamW (0.9, 0.98), weight decay 0.05, lr 1e-4 with linear warm-up + cosine decay, grad-clip
1.0. The best checkpoint is selected by validation RR@1 (T2S + S2T).

## Evaluation

```bash
# ERS configuration on the validation split (index space x node-similarity mode, then I_max sweep)
python scripts/tune_ers.py --run runs/daer_s0 --max_queries 1500

# Text2Shape test: exhaustive HAF scoring + ERS, Uni3D-g zero-shot baseline
python scripts/evaluate.py --out results/text2shape_test.json \
  --runs "3DAlign-DAER s0=runs/daer_s0" --ers_runs "3DAlign-DAER s0"

# Larger-gallery text->3D: 7,452 test captions vs all 14,899 Text2Shape shapes
python scripts/eval_large_gallery.py --out results/large_gallery_t2s.json --runs "..."

# DiskANN baseline row (separate Python 3.11 venv)
.venv-diskann/bin/python scripts/diskann_baseline.py
```

## Requirements

Python 3.12 with `pip install -r requirements.txt` (torch 2.6 + cu124, open_clip, timm,
faiss-cpu, pynrrd). The DiskANN baseline needs a separate Python 3.11 environment
(`diskannpy` ships no cp312 wheel); `run.sh` creates both automatically.

## Repo layout

```
daer/            package: encoders (Uni3D-g / EVA02), haf, dap (MCTS), ers, retrieval,
                 features, metrics, text2shape data loading, global_heads
scripts/         train / eval / ERS tuning / data-pipeline entry points
run.sh           end-to-end pipeline: env -> data -> features -> training -> ERS tuning -> eval
requirements.txt
```