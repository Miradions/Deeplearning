#!/bin/bash -l
#SBATCH --job-name=ppo-runtime
#SBATCH --clusters=wice
#SBATCH --partition=batch
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:30:00
#SBATCH --output=ppo-runtime-%j.out
#SBATCH --error=ppo-runtime-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
module load PyTorch-bundle/2.1.2-foss-2023a-CUDA-12.1.1
module load Mesa/23.1.4-GCCcore-12.3.0
source .venv-aloha/bin/activate
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1
source_run=$(sed -n 's/^RUN_DIR=//p' slurm-aloha-ppo-62733308_2.out | head -n 1)
test -n "$source_run"
test -f "$source_run/best_model.zip"
exec python project-files/scripts/benchmark_ppo.py \
    --config "$source_run/config.yaml" --init-from "$source_run" \
    --workers 4 16 --steps 65536 --rollout-size 2048 --repeats 3 \
    --output "runs/benchmarks/ppo-runtime-${SLURM_JOB_ID}.json"
