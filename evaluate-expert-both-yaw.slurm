#!/bin/bash -l
#SBATCH --job-name=expert-both-yaw
#SBATCH --clusters=wice
#SBATCH --partition=batch
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=01:00:00
#SBATCH --output=expert-both-yaw-%j.out
#SBATCH --error=expert-both-yaw-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
arm=${1:?Pass yaw or zero}
case "$arm" in
  yaw) config=project-files/configs/bc_stack_both_yaw.yaml
       set=project-files/evaluation/stack_expert_both_yaw_v1.json ;;
  zero) config=project-files/configs/bc_stack_both_equal_budget.yaml
        set=project-files/evaluation/stack_expert_both_zero_yaw_v1.json ;;
  *) echo "arm must be yaw or zero" >&2; exit 2 ;;
esac
module load PyTorch-bundle/2.1.2-foss-2023a-CUDA-12.1.1
module load Mesa/23.1.4-GCCcore-12.3.0
source .venv-aloha/bin/activate
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
mkdir -p results
exec python project-files/scripts/evaluate_scripted_expert.py --config "$config" \
    --eval-set "$set" --output "results/expert-both-yaw-${arm}-${SLURM_JOB_ID}.json" \
    --min-success-rate 0.95
