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
python project-files/scripts/make_eval_set.py \
  --name lift_check_1cm_v1 --seed 20261118 --n 50 \
  --jitter-x 0.01 --jitter-y 0.01 --yaw 0

for pair in 62724955:0 62724956:1 62724957:2; do
  job=${pair%:*}
  seed=${pair#*:}
  run_dir=$(sed -n 's/^RUN_DIR=//p' "slurm-aloha-ppo-${job}_${seed}.out" | head -n 1)
  echo "=== SEED $seed ==="
  python project-files/agents/evaluate.py "$run_dir" \
    --eval-set project-files/evaluation/lift_check_1cm_v1.json \
    --output "$run_dir/evaluation-1cm.json"
done
