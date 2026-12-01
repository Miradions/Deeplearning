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
python project-files/scripts/check_diagnostic_runtime.py
python -m pip check
DATA_DIR=project-files/evaluation/ood-generalization-v1
mkdir -p "$DATA_DIR"
python project-files/scripts/ood_generalization.py prepare --split development --output-dir "$DATA_DIR"
python project-files/scripts/ood_generalization.py prepare --split locked --output-dir "$DATA_DIR"
python project-files/scripts/ood_generalization.py validate --data-dir "$DATA_DIR"
echo "OOD_SETS_READY=$DATA_DIR"
