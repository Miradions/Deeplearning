#!/bin/bash -l
#SBATCH --job-name=final-test-both
#SBATCH --clusters=wice
#SBATCH --partition=batch
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=02:00:00
#SBATCH --output=final-test-both-%j.out
#SBATCH --error=final-test-both-%j.err

# Untouched both-random test (journal section 24): 200 starts, movable X +-5 / Y +-10 cm,
# target X +-4 / Y +-10 cm, >= 10 cm apart, zero yaw, seed 20261194 (never used before).
# FINAL checkpoints only:
#   both-random PPO-from-imitation seeds 0/1/2 (array job $1),
#   wide fixed-target PPO-from-imitation seeds 0/1/2 (job 62743132) as zero-shot baselines.
# Usage: sbatch evaluate-final-test-both.slurm BOTH_PPO_FROM_BC_JOB
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
both_job=${1:?Pass the both-random PPO-from-imitation array job number}
[[ "$both_job" =~ ^[0-9]+$ ]]
module load PyTorch-bundle/2.1.2-foss-2023a-CUDA-12.1.1
module load Mesa/23.1.4-GCCcore-12.3.0
source .venv-aloha/bin/activate
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1

runs=()
for seed in 0 1 2; do
    run=$(sed -n 's/^RUN_DIR=//p' "ppo-from-bc-${both_job}_${seed}.out" | head -n 1)
    test -f "$run/final_model.zip"
    runs+=("both_ppo_bc_s${seed}=$run")
done
for seed in 0 1 2; do
    run=$(sed -n 's/^RUN_DIR=//p' "ppo-from-bc-62743132_${seed}.out" | head -n 1)
    test -f "$run/final_model.zip"
    runs+=("wide_ppo_bc_s${seed}=$run")
done

archive="results/final-test-both-${SLURM_JOB_ID}"
test ! -e "$archive"
sha256sum project-files/evaluation/stack_test_both_v1.json
python project-files/scripts/evaluate_final_test.py \
    --eval-set project-files/evaluation/stack_test_both_v1.json \
    --output-dir "$archive" "${runs[@]}"
echo "ARCHIVE_DIR=$archive"
