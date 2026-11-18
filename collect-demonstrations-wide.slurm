#!/bin/bash -l
#SBATCH --job-name=expert-demos-wide
#SBATCH --clusters=wice
#SBATCH --partition=batch
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:30:00
#SBATCH --output=expert-demos-wide-%j.out
#SBATCH --error=expert-demos-wide-%j.err
# Wide-range expert corpus (X +-5, Y +-10 cm, zero yaw), 400 episodes, unused seed.
# The expert fails ~1% at far Y (tilt > 5 deg after placing); the gate requires >= 98%
# usable episodes and every attempted episode stays in the corpus and metadata.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
module load PyTorch-bundle/2.1.2-foss-2023a-CUDA-12.1.1
module load Mesa/23.1.4-GCCcore-12.3.0
source .venv-aloha/bin/activate
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1
exec python project-files/scripts/collect_expert_demos.py \
    --config project-files/configs/bc_stack_wide.yaml \
    --episodes 400 --seed 20261191 --min-success-rate 0.98 \
    --output-dir "runs/demonstrations/stackwide-${SLURM_JOB_ID}"
