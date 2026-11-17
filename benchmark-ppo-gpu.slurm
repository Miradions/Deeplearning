#!/bin/bash -l
#SBATCH --job-name=ppo-gpu-runtime
#SBATCH --clusters=wice
#SBATCH --partition=gpu_a100_debug
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=1
#SBATCH --time=00:20:00
#SBATCH --output=ppo-gpu-runtime-%j.out
#SBATCH --error=ppo-gpu-runtime-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
module load PyTorch-bundle/2.1.2-foss-2023a-CUDA-12.1.1
module load Mesa/23.1.4-GCCcore-12.3.0
source .venv-aloha/bin/activate
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
python -c 'import torch; assert torch.cuda.is_available(), "No allocated CUDA device"; print(torch.__version__, torch.cuda.get_device_name(0))'
source_run=$(sed -n 's/^RUN_DIR=//p' slurm-aloha-ppo-62733308_2.out | head -n 1)
test -n "$source_run"
test -f "$source_run/best_model.zip"
exec python project-files/scripts/benchmark_ppo.py \
    --config "$source_run/config.yaml" --init-from "$source_run" \
    --workers 16 --devices cpu cuda --steps 65536 --rollout-size 2048 --repeats 3 \
    --output "runs/benchmarks/ppo-gpu-runtime-${SLURM_JOB_ID}.json"
