#!/bin/bash -l
#SBATCH --job-name=expert-demos-both
#SBATCH --clusters=wice
#SBATCH --partition=batch
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:30:00
#SBATCH --output=expert-demos-both-%j.out
#SBATCH --error=expert-demos-both-%j.err
# Both cubes random (journal section 24): movable X +-5 / Y +-10 cm, target X +-4 / Y +-10 cm,
# centres at least 10 cm apart, zero yaw. 600 episodes, unused seed 20261195.
# Gate: >= 95% usable episodes; every attempted episode stays in the corpus and metadata.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
module load PyTorch-bundle/2.1.2-foss-2023a-CUDA-12.1.1
module load Mesa/23.1.4-GCCcore-12.3.0
source .venv-aloha/bin/activate
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1
exec python project-files/scripts/collect_expert_demos.py \
    --config project-files/configs/bc_stack_both.yaml \
    --episodes 600 --seed 20261195 --min-success-rate 0.95 \
    --output-dir "runs/demonstrations/stackboth-${SLURM_JOB_ID}"
