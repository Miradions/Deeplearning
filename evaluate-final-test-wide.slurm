#!/bin/bash -l
#SBATCH --job-name=final-test-wide
#SBATCH --clusters=wice
#SBATCH --partition=batch
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=02:00:00
#SBATCH --output=final-test-wide-%j.out
#SBATCH --error=final-test-wide-%j.err

# Untouched wide test (journal section 23): fresh 200 poses, X +-5, Y +-10 cm, zero yaw,
# generator seed 20261192 (never used before). FINAL checkpoints only:
#   wide PPO-from-imitation seeds 0/1/2 (array job $1),
#   +-4 cm PPO-from-imitation seeds 0/1/2 (job 62741759) and the two pure-PPO finals
#   (job 62738758) as zero-shot baselines on the same poses.
# Usage: sbatch evaluate-final-test-wide.slurm WIDE_PPO_FROM_BC_JOB
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
wide_job=${1:?Pass the wide PPO-from-imitation array job number}
[[ "$wide_job" =~ ^[0-9]+$ ]]
module load PyTorch-bundle/2.1.2-foss-2023a-CUDA-12.1.1
module load Mesa/23.1.4-GCCcore-12.3.0
source .venv-aloha/bin/activate
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1

runs=()
for seed in 0 1 2; do
    run=$(sed -n 's/^RUN_DIR=//p' "ppo-from-bc-${wide_job}_${seed}.out" | head -n 1)
    test -f "$run/final_model.zip"
    runs+=("wide_ppo_bc_s${seed}=$run")
done
for seed in 0 1 2; do
    run=$(sed -n 's/^RUN_DIR=//p' "ppo-from-bc-62741759_${seed}.out" | head -n 1)
    test -f "$run/final_model.zip"
    runs+=("cm4_ppo_bc_s${seed}=$run")
done
runs+=("pure_ppo_s0=runs/stack4cm_original_reward_continuation_seed0_20261117T182922465189Z"
       "pure_ppo_s2=runs/stack4cm_original_reward_continuation_seed2_20261117T182922465588Z")

archive="results/final-test-wide-${SLURM_JOB_ID}"
test ! -e "$archive"
sha256sum project-files/evaluation/stack_test_wide_v1.json
python project-files/scripts/evaluate_final_test.py \
    --eval-set project-files/evaluation/stack_test_wide_v1.json \
    --output-dir "$archive" "${runs[@]}"
echo "ARCHIVE_DIR=$archive"
