#!/bin/bash -l
#SBATCH --job-name=stack-bc-wide
#SBATCH --clusters=wice
#SBATCH --partition=batch
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:30:00
#SBATCH --array=0-2
#SBATCH --output=stack-bc-%A_%a.out
#SBATCH --error=stack-bc-%A_%a.err
# Identical to train-bc.slurm except --drop-failed-demos: unsuccessful expert episodes
# stay in the corpus but are excluded from fitting (ids recorded in metadata.json).
# Logs keep the stack-bc-JOB_SEED name so train-ppo-from-bc.slurm finds the runs.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
dataset_dir=${1:?Pass the completed expert demonstration directory}
test -f "$dataset_dir/metadata.json"
test -f "$dataset_dir/demonstrations.npz"
module load PyTorch-bundle/2.1.2-foss-2023a-CUDA-12.1.1
module load Mesa/23.1.4-GCCcore-12.3.0
source .venv-aloha/bin/activate
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1
exec python project-files/agents/train_bc.py "$dataset_dir" \
    --seed "${SLURM_ARRAY_TASK_ID:?Use sbatch}" \
    --epochs 40 --batch-size 256 --learning-rate 0.001 --drop-failed-demos
