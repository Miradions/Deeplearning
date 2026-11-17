#!/bin/bash -l
#SBATCH --job-name=stack4cm-continue
#SBATCH --clusters=wice
#SBATCH --partition=batch
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --signal=B:TERM@120
#SBATCH --array=0-1
#SBATCH --output=stack4cm-continue-%A_%a.out
#SBATCH --error=stack4cm-continue-%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
case "${SLURM_ARRAY_TASK_ID:?Use sbatch}" in
    0) source_index=0; seed=0 ;;
    1) source_index=2; seed=2 ;;
    *) exit 1 ;;
esac
source_run=$(sed -n 's/^RUN_DIR=//p' "entropy-compare-62735412_${source_index}.out" | head -n 1)
test -n "$source_run"
for file in config.yaml metadata.json final_model.zip vecnormalize.pkl; do test -f "$source_run/$file"; done
module load PyTorch-bundle/2.1.2-foss-2023a-CUDA-12.1.1
module load Mesa/23.1.4-GCCcore-12.3.0
source .venv-aloha/bin/activate
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1
echo "CONTINUATION source=$source_run seed=$seed additional_transitions=2048000"
sha256sum "$source_run/final_model.zip" "$source_run/vecnormalize.pkl" "$source_run/config.yaml"
exec python project-files/agents/train_ppo.py \
    --config "$source_run/config.yaml" --seed "$seed" --resume "$source_run" \
    --set name=stack4cm_original_reward_continuation \
    --set train.total_timesteps=2048000
