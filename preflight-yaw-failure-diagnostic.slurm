#!/bin/bash -l
#SBATCH --job-name=yaw-diag-preflight
#SBATCH --clusters=wice
#SBATCH --partition=batch
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=yaw-failure-preflight-%j.out
#SBATCH --error=yaw-failure-preflight-%j.err
set -euo pipefail
phase=working-directory
report_exit() {
    local status=$?
    if [[ $status -eq 0 ]]; then
        echo "YAW_DIAGNOSTIC_PREFLIGHT=PASS tests=all checkpoints=12 datasets=verified pose_set=verified"
    else
        echo "YAW_DIAGNOSTIC_PREFLIGHT=FAIL phase=$phase exit_status=$status" >&2
    fi
}
trap report_exit EXIT
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"

phase=environment
module load PyTorch-bundle/2.1.2-foss-2023a-CUDA-12.1.1
module load Mesa/23.1.4-GCCcore-12.3.0
source .venv-aloha/bin/activate
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD/project-files${PYTHONPATH:+:$PYTHONPATH}"

sb3_version=$(python -c 'import stable_baselines3; print(stable_baselines3.__version__)')
[[ "$sb3_version" == "2.4.1" ]] || {
    echo "Expected stable-baselines3 2.4.1; found $sb3_version" >&2
    exit 1
}
python -c \
    'from agents.common import StackingEnv; print("MUJOCO_RUNTIME=available")'

phase=regression-tests
python - <<'PY'
import importlib
import sys
import unittest
from pathlib import Path

tests_dir = Path('project-files/tests').resolve()
sys.path.insert(0, str(tests_dir))
loader = unittest.TestLoader()
suite = unittest.TestSuite()
modules = (
    'test_yaw_experiment_plan',
    'test_yaw_failure_diagnostic',
    'test_final_test_reporting',
)
for name in modules:
    suite.addTests(loader.loadTestsFromModule(importlib.import_module(name)))

result = unittest.TextTestRunner(verbosity=2).run(suite)
if result.skipped:
    print('SKIPPED_TESTS=' + ','.join(test.id() for test, _ in result.skipped), file=sys.stderr)
if not result.wasSuccessful() or result.skipped:
    raise SystemExit(1)
print(f'REGRESSION_TESTS=PASS tests={result.testsRun} skipped=0')
PY

phase=checkpoint-artifacts
run_from_log() {
    local log=$1
    local -a matches=()
    [[ -s "$log" ]] || { echo "Missing run log: $log" >&2; return 1; }
    mapfile -t matches < <(sed -n 's/^RUN_DIR=//p' "$log")
    [[ ${#matches[@]} -eq 1 && -n "${matches[0]}" ]] || {
        echo "Expected exactly one RUN_DIR in $log" >&2
        return 1
    }
    [[ -d "${matches[0]}" ]] || {
        echo "Saved run directory unavailable: ${matches[0]}" >&2
        return 1
    }
    printf '%s\n' "${matches[0]}"
}

runs=()
add_run() {
    local label=$1
    local log=$2
    local run
    local artifact
    run=$(run_from_log "$log") || return 1
    for artifact in config.yaml metadata.json final_model.zip vecnormalize.pkl; do
        [[ -s "$run/$artifact" ]] || {
            echo "$label: missing or empty $run/$artifact" >&2
            return 1
        }
    done
    runs+=("$label=$run")
    echo "RUN_DIR_OK label=$label path=$run"
}

for seed in 0 1 2; do
    add_run "yaw_bc_s${seed}" "stack-bc-62909315_${seed}.out"
done
for seed in 0 1 2; do
    add_run "zero_bc_s${seed}" "stack-bc-62909316_${seed}.out"
done
for seed in 0 1 2; do
    add_run "yaw_ppo_s${seed}" "ppo-both-yaw-62909317_${seed}.out"
done
for seed in 0 1 2; do
    add_run "zero_ppo_s${seed}" "ppo-both-yaw-62909318_${seed}.out"
done
[[ ${#runs[@]} -eq 12 ]] || { echo "Expected 12 checkpoint directories" >&2; exit 1; }

phase=pose-set
eval_set=project-files/evaluation/stack_yaw_diagnostic_pairs_v1.json
if [[ -e "$eval_set" ]]; then
    echo "POSE_SET=EXISTS_VERIFYING_ONLY path=$eval_set"
else
    python project-files/scripts/yaw_failure_diagnostic.py prepare \
        --config project-files/configs/bc_stack_both_yaw.yaml \
        --output "$eval_set"
    echo "POSE_SET=GENERATED path=$eval_set"
fi
[[ -s "$eval_set" ]] || { echo "Pose set is missing or empty: $eval_set" >&2; exit 1; }
sha256sum "$eval_set"

phase=input-preflight
python project-files/scripts/yaw_failure_diagnostic.py preflight \
    --eval-set "$eval_set" "${runs[@]}"

phase=complete
echo "PREFLIGHT_SUMMARY tests=passed checkpoints=${#runs[@]} episodes_run=0 training_started=false"
