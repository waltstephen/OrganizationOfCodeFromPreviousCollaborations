#!/usr/bin/env bash
# Single entry point: environment -> data -> frozen Uni3D-g features -> training -> evaluation.
# GPUs: GPU_A / GPU_B (physical ids, default 1 and 2).  Logs go to logs/, results to results/.
# Steps that already produced their outputs are skipped (delete the output to re-run a step).
set -euo pipefail
cd "$(dirname "$0")"
GPU_A=${GPU_A:-1}
GPU_B=${GPU_B:-2}
P1=${P1:-3000}   # phase-1 steps (contrastive pre-training with A_initial)
P2=${P2:-6000}   # phase-2 steps (MCTS-guided; A_initial for the w/o-MCTS ablation)
export PYTHONPATH=$PWD HF_HOME=$PWD/.hf_cache
PY=.venv/bin/python

# 0. environments (main: Python 3.12; DiskANN baseline: Python 3.11 because diskannpy has no cp312 wheel)
if [ ! -x "$PY" ]; then uv venv .venv --python 3.12 && uv pip install --python "$PY" -r requirements.txt; fi
if [ ! -x .venv-diskann/bin/python ]; then
  uv venv .venv-diskann --python 3.11 && uv pip install --python .venv-diskann/bin/python diskannpy==0.7.0 numpy
fi
mkdir -p logs results runs

# 1. data + checkpoints
bash scripts/download_data.sh

# 2. voxel axis convention for Uni3D-g (validation split only)
[ -f data/orientation.json ] || CUDA_VISIBLE_DEVICES=$GPU_A $PY scripts/calibrate_orientation.py 2>&1 | tee logs/calibrate_orientation.log

# 3. frozen Uni3D-g token features (texts and shapes in parallel)
if [ ! -f features/text2shape/test_shape_tokens.npy ]; then
  CUDA_VISIBLE_DEVICES=$GPU_B $PY scripts/extract_features.py --part texts > logs/extract_texts.log 2>&1 &
  CUDA_VISIBLE_DEVICES=$GPU_A $PY scripts/extract_features.py --part shapes > logs/extract_shapes.log 2>&1
  wait
fi

# 4-7. Two GPU queues.  Queue A trains the MCTS runs (~55 min each); queue B trains the cheaper runs,
#      then picks the ERS configuration on val with runs/daer_s0 and runs the larger-gallery evaluation.
train() {  # gpu name args...
  local gpu=$1 name=$2; shift 2
  [ -f "runs/$name/last.pt" ] && return 0
  CUDA_VISIBLE_DEVICES=$gpu $PY scripts/train.py --out "runs/$name" --phase1_steps "$P1" --phase2_steps "$P2" "$@" \
    > "logs/train_$name.log" 2>&1
}
ers_opt() { $PY -c "import json; print(json.load(open('results/ers_selected.json'))['$1'])"; }
(
  train "$GPU_A" daer_s0 --mcts 1 --seed 0
  train "$GPU_A" daer_s1 --mcts 1 --seed 1
) &
(
  train "$GPU_B" haf_no_mcts_s0 --mcts 0 --seed 0
  train "$GPU_B" global_s0 --arch global --mcts 0 --seed 0
  train "$GPU_B" haf_no_mcts_s1 --mcts 0 --seed 1
  # reward ablation (alpha = 1): train "$GPU_B" daer_alpha1_s0 --mcts 1 --alpha 1 --seed 0
  # 5. ERS configuration chosen on the validation split with the main DAER model
  while [ ! -f runs/daer_s0/last.pt ]; do sleep 30; done
  [ -f results/ers_selected.json ] || CUDA_VISIBLE_DEVICES=$GPU_B $PY scripts/tune_ers.py --run runs/daer_s0 \
    --max_queries 1500 > logs/tune_ers_val.log 2>&1
  # 7. larger-gallery text->3D: 7,452 test captions vs all 14,899 Text2Shape shapes
  CUDA_VISIBLE_DEVICES=$GPU_B $PY scripts/eval_large_gallery.py --out results/large_gallery_t2s.json \
    --ers_space "$(ers_opt space)" --ers_mode "$(ers_opt mode)" \
    --runs "3DAlign-DAER s0=runs/daer_s0" "HAF w/o MCTS s0=runs/haf_no_mcts_s0" "Global MLP heads=runs/global_s0" \
    > logs/eval_large_gallery.log 2>&1
  .venv-diskann/bin/python scripts/diskann_baseline.py >> logs/eval_large_gallery.log 2>&1
) &
wait

# 6. Text2Shape test (standard protocol); ERS for the main DAER / w/o-MCTS runs
CUDA_VISIBLE_DEVICES=$GPU_A $PY scripts/evaluate.py --out results/text2shape_test.json \
  --ers_space "$(ers_opt space)" --ers_mode "$(ers_opt mode)" \
  --runs "3DAlign-DAER s0=runs/daer_s0" "3DAlign-DAER s1=runs/daer_s1" "HAF w/o MCTS s0=runs/haf_no_mcts_s0" \
         "HAF w/o MCTS s1=runs/haf_no_mcts_s1" "Global MLP heads=runs/global_s0" \
  --ers_runs "3DAlign-DAER s0" "3DAlign-DAER s1" "HAF w/o MCTS s0" "HAF w/o MCTS s1" \
  > logs/eval_text2shape_test.log 2>&1
