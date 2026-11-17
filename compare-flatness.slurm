#!/bin/bash -l
#SBATCH --job-name=flatness-compare
#SBATCH --clusters=wice
#SBATCH --partition=batch
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --signal=B:TERM@120
#SBATCH --array=0-7%4
#SBATCH --output=flatness-compare-%A_%a.out
#SBATCH --error=flatness-compare-%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
index=${SLURM_ARRAY_TASK_ID:?Use sbatch}
if (( index < 4 )); then source_job=62733307; source_seed=0
else source_job=62733308; source_seed=2; fi
replicate=$(( (index % 4) / 2 ))
continuation_seed=$((100 + replicate))
if (( index % 2 == 0 )); then weight=0.0; branch=control
else weight=0.5; branch=flatness; fi
source_run=$(sed -n 's/^RUN_DIR=//p' "slurm-aloha-ppo-${source_job}_${source_seed}.out" | head -n 1)
test -n "$source_run"
for artifact in config.yaml best_model.zip best_vecnormalize.pkl; do test -f "$source_run/$artifact"; done
module load PyTorch-bundle/2.1.2-foss-2023a-CUDA-12.1.1
module load Mesa/23.1.4-GCCcore-12.3.0
source .venv-aloha/bin/activate
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1
echo "FLATNESS source_seed=$source_seed continuation_seed=$continuation_seed branch=$branch weight=$weight"
sha256sum "$source_run/best_model.zip" "$source_run/best_vecnormalize.pkl" "$source_run/config.yaml"
exec python project-files/agents/train_ppo.py --config "$source_run/config.yaml" \
    --seed "$continuation_seed" --init-from "$source_run" \
    --set "name=stack4cm_flatness_source${source_seed}_${branch}" \
    --set "env.carry_flatness_weight=$weight" \
    --set env.carry_flatness_scale_deg=20.0 \
    --set train.total_timesteps=1024000
