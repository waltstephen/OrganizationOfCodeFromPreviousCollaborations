#!/usr/bin/env bash
# Single entry point for the full pipeline. Usage: bash run.sh            (everything, sequentially)
#                                                      bash run.sh gsm8k mmlu (only these benchmarks)
# LLM calls go to the OpenAI-compatible llmproxy gateway; credentials are read at runtime from the environment
# (LLMPROXY_BASE_URL, LLMPROXY_API_KEY) or ~/.llmproxy.env. Logs -> logs/, per-problem jsonl -> results/.
# DALA policies are trained with the message-value target restricted to broadcast messages (dala/mappo.py).
# Finished trainings/evaluations are skipped/resumed, so re-running is cheap.
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python
MODEL=${MODEL:-gpt-4-1106-preview}
CONCURRENCY=${CONCURRENCY:-16}  # parallel API requests per process
mkdir -p logs results runs
BENCHES=("$@")
[ ${#BENCHES[@]} -eq 0 ] && BENCHES=(gsm8k mmlu multiarith svamp aqua math500 humaneval)

train() {  # $1 benchmark  $2 info  $3 run name  [extra args]
  local b=$1 info=$2 name=$3; shift 3
  [ -f "runs/$name/policy.pt" ] || $PY main.py train --model "$MODEL" --concurrency "$CONCURRENCY" --benchmark "$b" \
      --info "$info" --out "runs/$name" "$@" 2>&1 | tee -a "logs/train_$name.log"
}
evaluate() {  # $1 benchmark  $2 info  $3 methods  $4 log name  [extra args]
  local b=$1 info=$2 methods=$3 name=$4; shift 4
  $PY main.py eval --model "$MODEL" --concurrency "$CONCURRENCY" --benchmark "$b" --info "$info" \
      --methods "$methods" "$@" 2>&1 | tee -a "logs/eval_$name.log"
}

for b in "${BENCHES[@]}"; do
  baselines=vanilla,cot,sc,php,debate
  case $b in
    math500) train_args=(--iters 8 --batch 10) ;;  # 2% optimisation split = 10 problems
    humaneval) train_args=(--iters 8 --batch 3)    # 2% optimisation split = 3 problems
               baselines=vanilla,cot,sc,debate ;;  # PHP's answer-hint loop is undefined for code
    gsm8k|mmlu) train_args=() ;;                  # defaults: 10 iterations x 32 episodes
    *) train_args=(--iters 6 --batch 32) ;;
  esac
  # Main comparison (every agent sees the full problem).
  evaluate "$b" full "$baselines" "${b}_full"
  train "$b" full "${b}_full" "${train_args[@]}"
  evaluate "$b" full dala "${b}_full_dala" --policy "runs/${b}_full/policy.pt"
done

for b in gsm8k mmlu; do
  [[ " ${BENCHES[*]} " == *" $b "* ]] || continue
  # Distributed-information testbed: essential information distributed among agents.
  evaluate "$b" distributed debate "${b}_distributed"
  train "$b" distributed "${b}_distributed"
  evaluate "$b" distributed dala "${b}_distributed_dala" --policy "runs/${b}_distributed/policy.pt"
done

if [[ " ${BENCHES[*]} " == *" gsm8k "* ]]; then
  # Ablations on GSM8K, full-information setting.
  P=runs/gsm8k_full/policy.pt
  evaluate gsm8k full dala gsm8k_ablation --policy $P --bid length --tag dala_wo_value_learning
  evaluate gsm8k full dala gsm8k_ablation --policy $P --bid raw --tag dala_wo_value_density
  evaluate gsm8k full dala gsm8k_ablation --policy $P --no-tiers --tag dala_wo_tiered_content
  evaluate gsm8k full dala gsm8k_ablation --policy $P --static-budget --tag dala_wo_dynamic_budget
  train gsm8k full gsm8k_full_beta0 --beta 0
  evaluate gsm8k full dala gsm8k_ablation --policy runs/gsm8k_full_beta0/policy.pt --beta 0 \
      --tag dala_wo_cost_penalty
fi

$PY main.py summarize --results results --out results/summary.md
