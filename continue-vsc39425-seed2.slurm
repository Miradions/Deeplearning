#!/bin/bash -l
# Continue fresh both-random PPO seed 2 from job 62884078 for a fixed extra budget.
# Usage: sbatch --array=2 continue-vsc39425-seed2.slurm 62884078 2048000
# Source checkpoints are read-only; continuation writes a new run directory.
#SBATCH --job-name=continue-both-s2
#SBATCH --clusters=wice
#SBATCH --partition=batch
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=03:00:00
#SBATCH --signal=B:TERM@120
#SBATCH --output=ppo-continue-new-%A_%a.out
#SBATCH --error=ppo-continue-new-%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the project root under vsc39425}"
source_job=${1:?Pass the completed gradual PPO array job number}
extra=${2:?Pass additional timesteps}
[[ "$source_job" =~ ^[0-9]+$ && "$extra" =~ ^[0-9]+$ ]]
seed=${SLURM_ARRAY_TASK_ID:?Submit with --array=2}
[[ "$seed" == 2 ]]
source_run=$(sed -n 's/^RUN_DIR=//p' "ppo-gradual-${source_job}_${seed}.out" | head -n 1)
test -n "$source_run"
for artifact in final_model.zip vecnormalize.pkl config.yaml eval_set.json eval_log.csv metadata.json summary.json; do
    test -f "$source_run/$artifact"
done

module load PyTorch-bundle/2.1.2-foss-2023a-CUDA-12.1.1
module load Mesa/23.1.4-GCCcore-12.3.0
source .venv-aloha/bin/activate
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1

echo "PPO_CONTINUE seed=$seed source=$source_run extra=$extra"
sha256sum "$source_run/final_model.zip" "$source_run/vecnormalize.pkl" "$source_run/config.yaml"
exec python project-files/agents/train_ppo_from_bc.py --continue-from "$source_run" \
    --total-timesteps "$extra"
