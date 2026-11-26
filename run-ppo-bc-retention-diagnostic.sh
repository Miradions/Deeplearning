#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
test "$(git branch --show-current)" = improving || { echo 'Must run on improving' >&2; exit 2; }
git ls-files --error-unmatch project-files/evaluation/stack_test_both_retention_v1.json >/dev/null || {
  echo 'The diagnostic test set must be committed and pushed before launching jobs' >&2; exit 2;
}
python project-files/scripts/validate_ppo_retention_eval.py
for seed in 0 1 2; do
  test -f "ppo-both-yaw-62909318_${seed}.out"
  test -f "stack-bc-62909316_${seed}.out"
done
train_job=$(sbatch --parsable --array=0-2 train-ppo-bc-retention.slurm | cut -d';' -f1)
eval_job=$(sbatch --parsable --dependency=afterok:"$train_job" evaluate-ppo-bc-retention.slurm "$train_job" | cut -d';' -f1)
printf 'RETENTION_PPO=%s EVAL=%s\n' "$train_job" "$eval_job" | tee -a ppo-bc-retention-jobs.txt
