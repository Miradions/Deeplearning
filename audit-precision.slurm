#!/bin/bash -l
#SBATCH --job-name=precision-audit
#SBATCH --clusters=wice
#SBATCH --partition=batch
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:20:00
#SBATCH --output=precision-audit-%j.out
#SBATCH --error=precision-audit-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
module load PyTorch-bundle/2.1.2-foss-2023a-CUDA-12.1.1
module load Mesa/23.1.4-GCCcore-12.3.0
source .venv-aloha/bin/activate
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1

# Exact same best checkpoints as the earlier audit, so comparisons are interpretable.
for pair in 62733307:0 62733308:2; do
    job=${pair%:*}
    seed=${pair#*:}
    run_dir=$(sed -n 's/^RUN_DIR=//p' "slurm-aloha-ppo-${job}_${seed}.out" | head -n 1)
    test -n "$run_dir"
    test -f "$run_dir/best_model.zip"
    echo "=== PRECISION SEED $seed SOURCE_JOB $job ==="
    python project-files/agents/audit_policy.py "$run_dir" --best --trace-only \
        --rotation-set project-files/evaluation/rotation_only_v1.json
done
