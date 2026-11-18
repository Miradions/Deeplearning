#!/bin/bash -l
#SBATCH --job-name=final-test
#SBATCH --clusters=wice
#SBATCH --partition=batch
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=01:30:00
#SBATCH --output=final-test-%j.out
#SBATCH --error=final-test-%j.err

# Untouched-test evaluation of FINAL checkpoints (journal section 22):
#   PPO-from-imitation seeds 0/1/2 (array job given as $1) and the two latest
#   pure-PPO finals (original-reward continuations, job 62738758).
# 1) fresh 200-pose +-4 cm set (seed 20261190, never used before), primary;
# 2) wide position-only set (X +-5, Y +-10 cm), descriptive zero-shot check.
# Usage: sbatch evaluate-final-test.slurm 62741759
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
bc_ppo_job=${1:?Pass the PPO-from-imitation array job number}
[[ "$bc_ppo_job" =~ ^[0-9]+$ ]]
module load PyTorch-bundle/2.1.2-foss-2023a-CUDA-12.1.1
module load Mesa/23.1.4-GCCcore-12.3.0
source .venv-aloha/bin/activate
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1

runs=()
for seed in 0 1 2; do
    run=$(sed -n 's/^RUN_DIR=//p' "ppo-from-bc-${bc_ppo_job}_${seed}.out" | head -n 1)
    test -f "$run/final_model.zip"
    runs+=("ppo_bc_s${seed}=$run")
done
pure0=runs/stack4cm_original_reward_continuation_seed0_20261117T182922465189Z
pure2=runs/stack4cm_original_reward_continuation_seed2_20261117T182922465588Z
test -f "$pure0/final_model.zip"
test -f "$pure2/final_model.zip"
runs+=("pure_ppo_s0=$pure0" "pure_ppo_s2=$pure2")

archive="results/final-test-${SLURM_JOB_ID}"
test ! -e "$archive"
sha256sum project-files/evaluation/stack_test_4cm_v1.json project-files/evaluation/position_only_v1.json
python project-files/scripts/evaluate_final_test.py \
    --eval-set project-files/evaluation/stack_test_4cm_v1.json \
    --output-dir "$archive/test_4cm_200" "${runs[@]}"
python project-files/scripts/evaluate_final_test.py \
    --eval-set project-files/evaluation/position_only_v1.json \
    --output-dir "$archive/wide_position_only" "${runs[@]}"
echo "ARCHIVE_DIR=$archive"
