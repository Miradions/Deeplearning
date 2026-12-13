#!/bin/bash -l
#SBATCH --job-name=demos-both-yaw
#SBATCH --clusters=wice
#SBATCH --partition=batch
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=02:00:00
#SBATCH --output=demos-both-yaw-%j.out
#SBATCH --error=demos-both-yaw-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
arm=${1:?Pass yaw or zero}
case "$arm" in
  yaw) config=project-files/configs/bc_stack_both_yaw.yaml ;;
  zero) config=project-files/configs/bc_stack_both_equal_budget.yaml ;;
  *) echo "arm must be yaw or zero" >&2; exit 2 ;;
esac
module load PyTorch-bundle/2.1.2-foss-2023a-CUDA-12.1.1
module load Mesa/23.1.4-GCCcore-12.3.0
source .venv-aloha/bin/activate
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
seed=20261202
[[ "$arm" == zero ]] && seed=20261205
exec python project-files/scripts/collect_expert_demos.py --config "$config" \
    --episodes 600 --seed "$seed" --min-success-rate 0.95 \
    --exclude-pose-set project-files/evaluation/stack_expert_both_yaw_v1.json \
    --exclude-pose-set project-files/evaluation/stack_expert_both_zero_yaw_v1.json \
    --exclude-pose-set project-files/evaluation/stack_test_both_yaw_v1.json \
    --output-dir "runs/demonstrations/stackboth-${arm}-yaw-${SLURM_JOB_ID}"
