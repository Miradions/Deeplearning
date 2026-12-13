#!/bin/bash -l
#SBATCH --job-name=final-test-both2
#SBATCH --clusters=wice
#SBATCH --partition=batch
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=02:00:00
#SBATCH --output=final-test-both2-%j.out
#SBATCH --error=final-test-both2-%j.err

# Fresh both-random test v2 (journal section 25): 200 starts, seed 20261196, never used.
# FINAL checkpoints only, all on the same starts:
#   original   = first both-random PPO-from-imitation run, seeds 0/1/2 (job 62745595)
#   gradual    = gradual hand-over run, seeds 0/1/2 (array job $1)
#   continued  = original seeds 0 and 2 continued (array job $2)
# Usage: sbatch evaluate-both-v2.slurm GRADUAL_JOB CONTINUE_JOB
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
gradual_job=${1:?Pass the gradual hand-over array job number}
continue_job=${2:?Pass the continuation array job number}
[[ "$gradual_job" =~ ^[0-9]+$ ]]
[[ "$continue_job" =~ ^[0-9]+$ ]]
module load PyTorch-bundle/2.1.2-foss-2023a-CUDA-12.1.1
module load Mesa/23.1.4-GCCcore-12.3.0
source .venv-aloha/bin/activate
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1

runs=()
add() {  # label log
    local run
    run=$(sed -n 's/^RUN_DIR=//p' "$2" | head -n 1)
    test -f "$run/final_model.zip"
    runs+=("$1=$run")
}
for seed in 0 1 2; do add "original_s${seed}" "ppo-from-bc-62745595_${seed}.out"; done
for seed in 0 1 2; do add "gradual_s${seed}" "ppo-gradual-${gradual_job}_${seed}.out"; done
for seed in 0 2; do add "continued_s${seed}" "ppo-continue-${continue_job}_${seed}.out"; done

archive="results/final-test-both-v2-${SLURM_JOB_ID}"
test ! -e "$archive"
sha256sum project-files/evaluation/stack_test_both_v2.json
python project-files/scripts/evaluate_final_test.py \
    --eval-set project-files/evaluation/stack_test_both_v2.json \
    --output-dir "$archive" "${runs[@]}"
echo "ARCHIVE_DIR=$archive"
