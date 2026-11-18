#!/bin/bash
# Both cubes random: submit the whole pipeline at once; each step starts only if the
# previous one finished successfully (afterok). Run from the project root on VSC:
#   bash run-both-pipeline.sh
# 1. expert demonstrations (600 episodes, both cubes random)
# 2. three imitation students (failed expert episodes excluded from fitting)
# 3. PPO from each student, 3,072,000 interactions
# 4. untouched 200-start test of all final checkpoints
set -euo pipefail
cd "$(dirname "$0")"
jobid() { cut -d';' -f1; }

collect=$(sbatch --parsable collect-demonstrations-both.slurm | jobid)
bc=$(sbatch --parsable --dependency=afterok:"$collect" train-bc-wide.slurm \
     "runs/demonstrations/stackboth-${collect}" | jobid)
ppo=$(sbatch --parsable --dependency=afterok:"$bc" train-ppo-from-bc.slurm "$bc" 3072000 | jobid)
test=$(sbatch --parsable --dependency=afterok:"$ppo" evaluate-final-test-both.slurm "$ppo" | jobid)

echo "COLLECT=$collect BC=$bc PPO=$ppo TEST=$test"
echo "$(date -Iseconds) BOTH COLLECT=$collect BC=$bc PPO=$ppo TEST=$test" >> both-pipeline-jobs.txt
