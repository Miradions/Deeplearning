#!/bin/bash -l
#SBATCH --job-name=aloha-ppo
#SBATCH --clusters=wice
#SBATCH --partition=batch
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --signal=B:TERM@120
#SBATCH --array=0-2
#SBATCH --output=slurm-%x-%A_%a.out
#SBATCH --error=slurm-%x-%A_%a.err

set -euo pipefail

# Submit from the repository root: sbatch train.slurm CONFIG [extra trainer arguments].
# For a short CPU test use --partition=interactive --array=0 --time=00:10:00.
cd "${SLURM_SUBMIT_DIR:?Submit this script using sbatch from the repository root}"
config_path="${1:-project-files/configs/lift_shaped.yaml}"
if (( $# > 0 )); then shift; fi

# Load modules before activating the Linux venv, on every job invocation.
module load PyTorch-bundle/2.1.2-foss-2023a-CUDA-12.1.1
module load Mesa/23.1.4-GCCcore-12.3.0
source .venv-aloha/bin/activate

export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1

python -c 'import torch; assert torch.__version__.split("+")[0] == "2.1.2", torch.__version__'
python -m pip check

# Python starts the local simulation workers; do not start one trainer per CPU.
# The array index selects train.seeds, so there is one independent run per seed.
exec python project-files/agents/watch_policy.py "$config_path" \
  --nominal --episodes 1 \
  --video "$config_path/nominal-policy.mp4"
