#!/bin/bash
# Submit matched zero-yaw and +/-45-degree yaw arms. Requires the fresh evaluation
# JSONs to be generated, validated, committed, and pushed on improving first.
set -euo pipefail
cd "$(dirname "$0")"
test "$(git branch --show-current)" = improving || { echo 'Must run on improving' >&2; exit 2; }
for path in \
  project-files/evaluation/stack_expert_both_yaw_v1.json \
  project-files/evaluation/stack_expert_both_zero_yaw_v1.json \
  project-files/evaluation/stack_dev_both_yaw_v1.json \
  project-files/evaluation/stack_test_both_yaw_v1.json; do
    git ls-files --error-unmatch "$path" >/dev/null || {
        echo "$path must be committed and pushed before launching jobs" >&2; exit 2;
    }
done
python project-files/scripts/validate_yaw_eval_sets.py \
    --expert project-files/evaluation/stack_expert_both_yaw_v1.json \
    --development project-files/evaluation/stack_dev_both_yaw_v1.json \
    --test project-files/evaluation/stack_test_both_yaw_v1.json \
    --control-expert project-files/evaluation/stack_expert_both_zero_yaw_v1.json
jobid() { cut -d';' -f1; }

expert_yaw=$(sbatch --parsable evaluate-expert-both-yaw.slurm yaw | jobid)
expert_zero=$(sbatch --parsable evaluate-expert-both-yaw.slurm zero | jobid)
demos_yaw=$(sbatch --parsable --dependency=afterok:"$expert_yaw" collect-demonstrations-both-yaw.slurm yaw | jobid)
demos_zero=$(sbatch --parsable --dependency=afterok:"$expert_zero" collect-demonstrations-both-yaw.slurm zero | jobid)
bc_yaw=$(sbatch --parsable --dependency=afterok:"$demos_yaw" train-bc-wide.slurm \
    "runs/demonstrations/stackboth-yaw-yaw-${demos_yaw}" | jobid)
bc_zero=$(sbatch --parsable --dependency=afterok:"$demos_zero" train-bc-wide.slurm \
    "runs/demonstrations/stackboth-zero-yaw-${demos_zero}" | jobid)
ppo_yaw=$(sbatch --parsable --dependency=afterok:"$bc_yaw" train-ppo-both-yaw.slurm "$bc_yaw" yaw | jobid)
ppo_zero=$(sbatch --parsable --dependency=afterok:"$bc_zero" train-ppo-both-yaw.slurm "$bc_zero" zero | jobid)
test_job=$(sbatch --parsable --dependency=afterok:"$ppo_yaw":"$ppo_zero" \
    evaluate-final-test-both-yaw.slurm "$ppo_yaw" "$ppo_zero" | jobid)
manifest="both-yaw-comparison-jobs.txt"
printf '%s YAW_EXPERT=%s ZERO_EXPERT=%s YAW_DEMOS=%s ZERO_DEMOS=%s YAW_BC=%s ZERO_BC=%s YAW_PPO=%s ZERO_PPO=%s TEST=%s\n' \
    "$(date -Iseconds)" "$expert_yaw" "$expert_zero" "$demos_yaw" "$demos_zero" \
    "$bc_yaw" "$bc_zero" "$ppo_yaw" "$ppo_zero" "$test_job" | tee -a "$manifest"
