#!/usr/bin/env bash
# Single entry point of the CCG training and evaluation pipeline.
#   bash run.sh            -> every stage below, in order
#   bash run.sh <stage>... -> only the given stages
# Stages: setup data bt main texting ablation
# All GPU work runs on CUDA_VISIBLE_DEVICES (default 0); two training jobs share the GPU at a time.
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python
DATASETS="20ng reuters ohsumed dbpedia"
mkdir -p logs/train

train() {  # train <dataset> <method> <seed> [extra args]; log -> logs/train/<dataset>_<tag>_s<seed>.log
  local ds=$1 m=$2 s=$3; shift 3
  local tag=$m abl
  abl=$(printf '%s\n' "$@" | sed -n '/--ablation/{n;p}')
  [ -n "$abl" ] && tag="${m}_${abl}"
  $PY -m ccg.train --dataset "$ds" --method "$m" --seed "$s" "$@" > "logs/train/${ds}_${tag}_s${s}.log" 2>&1
}

stage_setup() {
  python3 -m pip install -q uv
  uv venv .venv -p python3.12
  uv pip install -p .venv/bin/python -r requirements.txt
  # transformers is pinned to 4.57.x in requirements.txt: 5.x swaps layers for kernels fetched from the HF hub
  # and its network trust check crashed runs. ccg/__init__.py also sets USE_HUB_KERNELS=NO, and `kernels` is
  # uninstalled here in case anything else pulls it in.
  uv pip uninstall -p .venv/bin/python kernels
}

stage_data() {
  $PY -m ccg.prepare_data --datasets $DATASETS
}

stage_bt() {  # back-translated environments E2 (German pivot) and E3 (French pivot)
  for ds in $DATASETS; do
    for p in de fr; do
      $PY -m ccg.backtranslate --dataset "$ds" --pivot "$p" > "logs/bt_${ds}_${p}.log" 2>&1
    done
  done
}

SEEDS=${SEEDS:-42}

stage_main() {  # RoBERTa baseline and full CCG on all datasets
  for s in $SEEDS; do
    for ds in $DATASETS; do
      train "$ds" roberta "$s" &
      train "$ds" ccg "$s"
      wait
    done
  done
}

stage_texting() {  # TextING baseline; batch size picked on validation mAP
  mkdir -p logs/tune_texting
  for ds in $DATASETS; do
    for bs in 4096 256 64; do
      $PY -m ccg.texting --dataset "$ds" --bs "$bs" --out "runs/tune_texting/${ds}_bs${bs}" \
        > "logs/tune_texting/${ds}_bs${bs}.log" 2>&1
    done
  done
}

stage_ablation() {  # component ablations: one component removed at a time, on Ohsumed, seed 42
  for abl in no_cgm no_ccr no_cil no_mpd no_rle; do
    train "${ABL_DATASET:-ohsumed}" ccg 42 --ablation "$abl"
  done
}

STAGES=${*:-setup data bt main texting ablation}
for st in $STAGES; do
  echo "=== stage $st ==="
  "stage_$st"
done
