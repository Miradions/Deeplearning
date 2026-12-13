#!/usr/bin/env bash
set -euo pipefail
cd "${VSC_DATA:?VSC_DATA is not set}/deep_learning/project"
test "$(git branch --show-current)" = improving
module load PyTorch-bundle/2.1.2-foss-2023a-CUDA-12.1.1
module load Mesa/23.1.4-GCCcore-12.3.0
unset PYTHONHOME PYTHONUSERBASE
source .venv-aloha/bin/activate
source project-files/scripts/diagnostic_environment.sh
filter_diagnostic_pythonpath
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
DATA_DIR=project-files/evaluation/ood-generalization-v1
DEV_ANALYSIS="${1:-}"
if (( $# > 1 )); then
  echo "Usage: bash preflight-ood-generalization.sh [development-analysis.json]" >&2
  exit 2
fi
python project-files/scripts/check_diagnostic_runtime.py
python -m pip check
python project-files/scripts/run_unittest_gate.py
if [[ -n "$DEV_ANALYSIS" ]]; then
  python project-files/scripts/validate_ood_generalization.py inputs --repo-root "$PWD" \
    --data-dir "$DATA_DIR" --development-analysis "$DEV_ANALYSIS"
else
  python project-files/scripts/validate_ood_generalization.py inputs --repo-root "$PWD" --data-dir "$DATA_DIR"
fi
echo 'OOD_GENERALIZATION_PREFLIGHT=PASS'
