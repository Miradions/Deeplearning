#!/bin/bash -l
# Evaluation only: 1 CPU, 8 GB, 24-hour cap; no trainer or checkpoint writer.
# Submit through sbatch; executable-bit changes are not required.
# Usage: sbatch --export=ALL evaluate-ood-generalization.slurm SPLIT DATA_DIR [DEV_ANALYSIS]
# Supply the committed development analysis for the locked split.
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --partition=batch
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=24:00:00
#SBATCH --output=ood-generalization-%j.out
set -euo pipefail
cd "${VSC_DATA:?VSC_DATA is not set}/deep_learning/project"
test "$(git branch --show-current)" = improving
SPLIT="${1:?split must be development or locked}"
DATA_DIR="${2:?data directory required}"
DEV_ANALYSIS="${3:-}"
unset SLURM_GET_USER_ENV SLURM_EXPORT_ENV PYTHONHOME PYTHONUSERBASE
module load PyTorch-bundle/2.1.2-foss-2023a-CUDA-12.1.1
module load Mesa/23.1.4-GCCcore-12.3.0
source .venv-aloha/bin/activate
source project-files/scripts/diagnostic_environment.sh
filter_diagnostic_pythonpath
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
python project-files/scripts/check_diagnostic_runtime.py
if [[ "$SPLIT" == locked ]]; then
  test -n "$DEV_ANALYSIS"
  test -f "$DEV_ANALYSIS"
  python project-files/scripts/validate_ood_generalization.py inputs --repo-root "$PWD" \
    --data-dir "$DATA_DIR" --development-analysis "$DEV_ANALYSIS"
  python project-files/scripts/ood_generalization.py evaluate --split locked \
    --data-dir "$DATA_DIR" --output-dir "results/ood-generalization-locked-${SLURM_JOB_ID}" \
    --development-analysis "$DEV_ANALYSIS"
else
  test "$SPLIT" = development
  python project-files/scripts/validate_ood_generalization.py inputs --repo-root "$PWD" --data-dir "$DATA_DIR"
  python project-files/scripts/ood_generalization.py evaluate --split development \
    --data-dir "$DATA_DIR" --output-dir "results/ood-generalization-development-${SLURM_JOB_ID}"
fi
ARCHIVE="results/ood-generalization-${SPLIT}-${SLURM_JOB_ID}"
python project-files/scripts/validate_ood_generalization.py archive --archive "$ARCHIVE" --split "$SPLIT" --data-dir "$DATA_DIR"
python project-files/scripts/ood_generalization.py analyze --archive "$ARCHIVE" --split "$SPLIT" \
  --output "$ARCHIVE/analysis.json"
echo "OOD_ARCHIVE=$ARCHIVE"
