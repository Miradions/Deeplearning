#!/bin/bash -l
#SBATCH --job-name=ppo-gradual
#SBATCH --clusters=wice
#SBATCH --partition=batch
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=03:00:00
#SBATCH --signal=B:TERM@120
#SBATCH --array=0-2
#SBATCH --output=ppo-gradual-%A_%a.out
#SBATCH --error=ppo-gradual-%A_%a.err

# PPO fine-tuning from imitation student <seed> of a train_bc array job, with a
# value-only warm-up and a decaying imitation loss (journal section 21) plus the gradual hand-over of section 25: 100 critic-only rollouts, then the actor learning rate ramps 0 -> full over 100 rollouts.
# Usage: sbatch train-ppo-from-bc.slurm BC_JOB [TOTAL_TIMESTEPS, default 1024000]
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the project root}"
bc_job=${1:?Pass the completed BC array job number}
[[ "$bc_job" =~ ^[0-9]+$ ]]
total=${2:-1024000}
[[ "$total" =~ ^[0-9]+$ ]]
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
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1

echo "PPO_FROM_BC seed=$seed source=$bc_run"
sha256sum "$bc_run/final_model.zip" "$bc_run/vecnormalize.pkl" "$bc_run/config.yaml"
exec python project-files/agents/train_ppo_from_bc.py --bc-run "$bc_run" --seed "$seed" \
    --total-timesteps "$total" --init-std 0.3 --critic-warmup-rollouts 100 --actor-lr-ramp-rollouts 100 \
    --bc-coef 1.0 --bc-decay 0.99 --bc-batch-size 256
