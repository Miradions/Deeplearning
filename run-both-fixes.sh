#!/bin/bash
# Two separate questions about the both-random runs (journal section 25), submitted together:
#   A. Were seeds 0 and 2 just slow?  Continue them for 2,048,000 more interactions.
#   B. Does a gradual hand-over prevent the early collapse?  New runs from the same
#      imitation students (job 62745594): 100 critic-only rollouts, then the actor
#      learning rate ramps up over 100 rollouts; 3,072,000 interactions, nothing else changed.
# Then one paired evaluation of all final checkpoints on a fresh 200-start test set.
# Run from the project root on VSC:   bash run-both-fixes.sh
set -euo pipefail
cd "$(dirname "$0")"
jobid() { cut -d';' -f1; }

gradual=$(sbatch --parsable train-ppo-from-bc-gradual.slurm 62745594 3072000 | jobid)
continued=$(sbatch --parsable --array=0,2 continue-ppo-from-bc.slurm 62745595 2048000 | jobid)
test=$(sbatch --parsable --dependency=afterok:"$gradual":"$continued" evaluate-both-v2.slurm \
       "$gradual" "$continued" | jobid)

echo "GRADUAL=$gradual CONTINUED=$continued TEST=$test"
echo "$(date -Iseconds) BOTH-FIXES GRADUAL=$gradual CONTINUED=$continued TEST=$test" >> both-pipeline-jobs.txt
