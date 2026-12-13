#!/bin/bash -l
#SBATCH --clusters=wice
#SBATCH --partition=interactive
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:10:00
#SBATCH --job-name=stack-check
#SBATCH --output=stack-check-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

module load PyTorch-bundle/2.1.2-foss-2023a-CUDA-12.1.1
module load Mesa/23.1.4-GCCcore-12.3.0
source .venv-aloha/bin/activate

export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
export OMP_NUM_THREADS=1

python project-files/scripts/test_stacking_env.py
python project-files/scripts/test_scripted_grasp_place.py \
  --episodes 20 --jitter-x 0.05 --jitter-y 0.10 --yaw 0.785
