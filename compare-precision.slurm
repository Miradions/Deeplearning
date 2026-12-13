#!/bin/bash -l
#SBATCH --job-name=precision-compare
#SBATCH --clusters=wice
#SBATCH --partition=batch
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --signal=B:TERM@120
#SBATCH --array=0-3
#SBATCH --output=precision-compare-%A_%a.out
#SBATCH --error=precision-compare-%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the project root}"

# Each pair starts from exactly the same immutable best checkpoint and normalizer.
case "${SLURM_ARRAY_TASK_ID:?Use sbatch}" in
    0) source_job=62733307; seed=0; delta=0.01; branch=control ;;
    1) source_job=62733307; seed=0; delta=0.005; branch=halfstep ;;
    2) source_job=62733308; seed=2; delta=0.01; branch=control ;;
    3) source_job=62733308; seed=2; delta=0.005; branch=halfstep ;;
    *) echo 'Unexpected array index' >&2; exit 1 ;;
esac
source_run=$(sed -n 's/^RUN_DIR=//p' "slurm-aloha-ppo-${source_job}_${seed}.out" | head -n 1)
test -n "$source_run"
for artifact in config.yaml best_model.zip best_vecnormalize.pkl; do
    test -f "$source_run/$artifact"
done
test -f project-files/evaluation/stack_check_4cm_v1.json

module load PyTorch-bundle/2.1.2-foss-2023a-CUDA-12.1.1
module load Mesa/23.1.4-GCCcore-12.3.0
source .venv-aloha/bin/activate
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1

echo "COMPARISON seed=$seed branch=$branch delta=$delta source=$source_run"
sha256sum "$source_run/best_model.zip" "$source_run/best_vecnormalize.pkl" \
    "$source_run/config.yaml" project-files/evaluation/stack_check_4cm_v1.json

# Inherit every source setting, including target_kl=0.02, rather than rebuilding
# the experiment from an older baseline. Only the EE increment limit differs within each pair.
exec python project-files/agents/train_ppo.py \
    --config "$source_run/config.yaml" --seed-index "$seed" \
    --init-from "$source_run" \
    --set "name=stack4cm_precision_comparison_${branch}" \
    --set "env.ee_delta_limit=$delta" \
    --set train.total_timesteps=1024000
