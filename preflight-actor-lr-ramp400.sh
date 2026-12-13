#!/bin/bash -l
set -euo pipefail
cd "$(dirname "$0")"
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
python project-files/scripts/run_unittest_gate.py
python project-files/scripts/validate_actor_lr_ramp400_eval_sets.py \
    --development project-files/evaluation/stack_dev_both_yaw_actor_ramp400_v1.json \
    --test project-files/evaluation/stack_test_both_yaw_actor_ramp400_v1.json
python project-files/scripts/validate_actor_lr_ramp400_inputs.py --phase training
python project-files/scripts/collect_actor_lr_ramp400_provenance.py \
    --output "results/actor-lr-ramp400-provenance-existing-$(date -u +%Y%m%dT%H%M%SZ).json"
echo 'ACTOR_LR_RAMP400_PREFLIGHT=PASS'
