#!/bin/bash -l
#SBATCH --job-name=ppo-both-yaw
#SBATCH --clusters=wice
#SBATCH --partition=batch
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=06:00:00
#SBATCH --signal=B:TERM@120
#SBATCH --array=0-2
#SBATCH --output=ppo-both-yaw-%A_%a.out
#SBATCH --error=ppo-both-yaw-%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
bc_job=${1:?Pass completed BC array job ID}
arm=${2:?Pass yaw or zero}
[[ "$bc_job" =~ ^[0-9]+$ ]]
case "$arm" in yaw|zero) ;; *) echo "arm must be yaw or zero" >&2; exit 2 ;; esac
seed=${SLURM_ARRAY_TASK_ID:?Use sbatch}
bc_run=$(sed -n 's/^RUN_DIR=//p' "stack-bc-${bc_job}_${seed}.out" | head -n 1)
test -n "$bc_run"
for artifact in final_model.zip vecnormalize.pkl config.yaml eval_set.json evaluation.json metadata.json; do
    test -f "$bc_run/$artifact"
done
module load PyTorch-bundle/2.1.2-foss-2023a-CUDA-12.1.1
module load Mesa/23.1.4-GCCcore-12.3.0
source .venv-aloha/bin/activate
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
echo "PPO_FROM_BC arm=$arm seed=$seed source=$bc_run"
exec python project-files/agents/train_ppo_from_bc.py --bc-run "$bc_run" \
    --seed "$seed" --total-timesteps 5120000 --init-std 0.3 \
    --critic-warmup-rollouts 100 --actor-lr-ramp-rollouts 100 \
    --bc-coef 1.0 --bc-decay 0.99 --bc-batch-size 256
