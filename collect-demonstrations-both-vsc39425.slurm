#!/bin/bash -l
# Fresh both-cubes-randomized demonstrations for a vsc39425-owned run.
# Data is written below runs/ in the submitted project directory.
# Usage: sbatch collect-demonstrations-both-vsc39425.slurm
# Dataset seed 20261198; development set is stack_dev_both_vsc39425_v1.
#SBATCH --job-name=demos-both-new
#SBATCH --clusters=wice
#SBATCH --partition=batch
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:30:00
#SBATCH --output=demos-both-new-%j.out
#SBATCH --error=demos-both-new-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the project root under vsc39425}"
module load PyTorch-bundle/2.1.2-foss-2023a-CUDA-12.1.1
module load Mesa/23.1.4-GCCcore-12.3.0
source .venv-aloha/bin/activate
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1
exec python project-files/scripts/collect_expert_demos.py \
    --config project-files/configs/bc_stack_both_vsc39425.yaml \
    --episodes 600 --seed 20261198 --min-success-rate 0.95 \
    --output-dir "runs/demonstrations/stackboth-vsc39425-${SLURM_JOB_ID}"
