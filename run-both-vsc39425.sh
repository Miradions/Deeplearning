#!/bin/bash
# Fresh demonstration -> BC -> PPO-from-imitation -> locked-test workflow.
# Submit only after approval and after confirming this sequence is not already running.
set -euo pipefail
cd "$(dirname "$0")"
test -n "${VSC_DATA:-}"
test -f project-files/evaluation/stack_dev_both_vsc39425_v1.json
test -f project-files/evaluation/stack_test_both_vsc39425_v1.json
test -f project-files/configs/bc_stack_both_vsc39425.yaml
test -f .venv-aloha/bin/activate
test ! -e both-vsc39425-jobs.txt
jobid() { cut -d';' -f1; }

collect=$(sbatch --parsable collect-demonstrations-both-vsc39425.slurm | jobid)
bc=$(sbatch --parsable --dependency=afterok:"$collect" train-bc-wide.slurm \
     "runs/demonstrations/stackboth-vsc39425-${collect}" | jobid)
ppo=$(sbatch --parsable --dependency=afterok:"$bc" train-ppo-from-bc-gradual.slurm \
     "$bc" 3072000 | jobid)
test=$(sbatch --parsable --dependency=afterok:"$ppo" evaluate-final-both-vsc39425.slurm \
       "$ppo" | jobid)

echo "FRESH_BOTH VSC_USER=vsc39425 COLLECT=$collect BC=$bc PPO_GRADUAL=$ppo TEST=$test"
echo "$(date -Iseconds) FRESH_BOTH COLLECT=$collect BC=$bc PPO_GRADUAL=$ppo TEST=$test" \
    >> both-vsc39425-jobs.txt
