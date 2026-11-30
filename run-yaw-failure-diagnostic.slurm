#!/bin/bash -l
#SBATCH --job-name=yaw-failure-diag
#SBATCH --clusters=wice
#SBATCH --partition=batch
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --export=ALL
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=yaw-failure-diagnostic-%j.out
#SBATCH --error=yaw-failure-diagnostic-%j.err
set -euo pipefail

phase=working-directory
archive=
report_exit() {
    local status=$?
    trap - EXIT
    if [[ $status -eq 0 ]]; then
        echo "YAW_DIAGNOSTIC=PASS job=${SLURM_JOB_ID:-unknown} output=${archive}"
    else
        echo "YAW_DIAGNOSTIC=FAIL job=${SLURM_JOB_ID:-unknown} phase=${phase} exit_status=${status}" >&2
    fi
    exit "$status"
}
trap report_exit EXIT

cd "${SLURM_SUBMIT_DIR:?Submit from project root}"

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
        echo "Saved run directory is unavailable: ${matches[0]}" >&2
        return 1
    }
    printf '%s\n' "${matches[0]}"
}

check_run_artifacts() {
    local label=$1
    local run_dir=$2
    local artifact
    for artifact in config.yaml metadata.json final_model.zip vecnormalize.pkl; do
        [[ -s "$run_dir/$artifact" ]] || {
            echo "$label: missing or empty $run_dir/$artifact" >&2
            return 1
        }
    done
}

runs=()
for seed in 0 1 2; do
    run=$(run_from_log "stack-bc-62909315_${seed}.out")
    check_run_artifacts "yaw_bc_s${seed}" "$run"
    runs+=("yaw_bc_s${seed}=$run")
done
for seed in 0 1 2; do
    run=$(run_from_log "stack-bc-62909316_${seed}.out")
    check_run_artifacts "zero_bc_s${seed}" "$run"
    runs+=("zero_bc_s${seed}=$run")
done
for seed in 0 1 2; do
    run=$(run_from_log "ppo-both-yaw-62909317_${seed}.out")
    check_run_artifacts "yaw_ppo_s${seed}" "$run"
    runs+=("yaw_ppo_s${seed}=$run")
done
for seed in 0 1 2; do
    run=$(run_from_log "ppo-both-yaw-62909318_${seed}.out")
    check_run_artifacts "zero_ppo_s${seed}" "$run"
    runs+=("zero_ppo_s${seed}=$run")
done

eval_set=project-files/evaluation/stack_yaw_diagnostic_pairs_v1.json
[[ -s "$eval_set" ]] || { echo "Missing locked pose set: $eval_set" >&2; exit 1; }
sha256sum "$eval_set"
archive="results/yaw-failure-diagnostic-${SLURM_JOB_ID}"

phase=environment
module load PyTorch-bundle/2.1.2-foss-2023a-CUDA-12.1.1
module load Mesa/23.1.4-GCCcore-12.3.0
unset PYTHONHOME PYTHONUSERBASE
source .venv-aloha/bin/activate
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
source project-files/scripts/diagnostic_environment.sh
filter_diagnostic_pythonpath
python project-files/scripts/check_diagnostic_runtime.py

phase=diagnostic-evaluation
python project-files/scripts/yaw_failure_diagnostic.py evaluate \
    --eval-set "$eval_set" --output-dir "$archive" "${runs[@]}"

phase=complete
