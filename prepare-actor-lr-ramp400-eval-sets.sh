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

make_set() {
    local name=$1 seed=$2 count=$3 output="project-files/evaluation/$1.json"
    if [[ ! -e "$output" ]]; then
        python project-files/scripts/make_eval_set.py \
            --name "$name" --seed "$seed" --n "$count" \
            --jitter-x 0.05 --jitter-y 0.10 --yaw 0.7853981633974483 \
            --target-jitter-x 0.04 --target-jitter-y 0.10 \
            --min-separation 0.10 --created 2026-12-01
    else
        echo "Existing set preserved; validating without regeneration: $output"
    fi
}

make_set stack_dev_both_yaw_actor_ramp400_v1 20261212 50
make_set stack_test_both_yaw_actor_ramp400_v1 20261213 200
python project-files/scripts/validate_actor_lr_ramp400_eval_sets.py \
    --development project-files/evaluation/stack_dev_both_yaw_actor_ramp400_v1.json \
    --test project-files/evaluation/stack_test_both_yaw_actor_ramp400_v1.json
sha256sum \
    project-files/evaluation/stack_dev_both_yaw_actor_ramp400_v1.json \
    project-files/evaluation/stack_test_both_yaw_actor_ramp400_v1.json
echo "Commit both validated JSON files to improving before training."
