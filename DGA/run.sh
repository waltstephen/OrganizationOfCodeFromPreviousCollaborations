#!/bin/bash
# Single entry point. `bash run.sh` runs everything sequentially on one GPU (default GPU 0):
#   setup -> base eval -> diffu-GRPO train + eval -> DGA train + eval.
# Individual stages (for running on several GPUs in parallel): bash run.sh {setup|base|<config name>}
#   where <config name> is any configs/<name>.yaml method config (train + eval), e.g.  GPU=1 bash run.sh dga
set -euo pipefail
cd "$(dirname "$0")"
GPU=${GPU:-0}
export CUDA_VISIBLE_DEVICES=$GPU
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python
mkdir -p logs results runs

setup() {
  if [ ! -x "$PY" ]; then
    uv venv .venv --python 3.12
    VIRTUAL_ENV=.venv uv pip install -r requirements.txt
  fi
}

eval_base() { $PY evaluate.py --name base >> logs/eval_base_countdown_256.log 2>&1; }

train_eval() {  # $1 = diffu_grpo | dga
  $PY train.py --config configs/common.yaml "configs/$1.yaml" >> "logs/train_$1.log" 2>&1
  $PY evaluate.py --name "$1" --adapter "runs/$1/final/policy" >> "logs/eval_$1_countdown_256.log" 2>&1
}

case "${1:-all}" in
  setup) setup ;;
  base) eval_base ;;
  all) setup; eval_base; train_eval diffu_grpo; train_eval dga ;;
  *) if [ -f "configs/$1.yaml" ]; then train_eval "$1"; else echo "unknown stage $1"; exit 1; fi ;;
esac
