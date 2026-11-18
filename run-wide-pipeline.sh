#!/bin/bash
# Submit the whole wide-range pipeline at once; each step starts only if the
# previous one finished successfully (afterok). Run from the project root on VSC:
#   bash run-wide-pipeline.sh
# 1. expert demonstrations (400 episodes, X +-5 / Y +-10 cm)
# 2. three imitation students (failed expert episodes excluded from fitting)
# 3. PPO from each student, 2,048,000 interactions
# 4. untouched 200-pose wide test of all final checkpoints
set -euo pipefail
cd "$(dirname "$0")"
jobid() { cut -d';' -f1; }

collect=$(sbatch --parsable collect-demonstrations-wide.slurm | jobid)
bc=$(sbatch --parsable --dependency=afterok:"$collect" train-bc-wide.slurm \
     "runs/demonstrations/stackwide-${collect}" | jobid)
ppo=$(sbatch --parsable --dependency=afterok:"$bc" train-ppo-from-bc.slurm "$bc" 2048000 | jobid)
test=$(sbatch --parsable --dependency=afterok:"$ppo" evaluate-final-test-wide.slurm "$ppo" | jobid)

echo "COLLECT=$collect BC=$bc PPO=$ppo TEST=$test"
echo "$(date -Iseconds) COLLECT=$collect BC=$bc PPO=$ppo TEST=$test" >> wide-pipeline-jobs.txt
