#!/bin/bash -l
#SBATCH --job-name=eval-sustained-bc
#SBATCH --clusters=wice
#SBATCH --partition=batch
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=eval-sustained-bc-%j.out
#SBATCH --error=eval-sustained-bc-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
train_job=${1:?Pass completed sustained-BC array job ID}
[[ "$train_job" =~ ^[0-9]+$ ]]

# Resolve every input from its tracked job log; never select a run by glob/order.
runs=()
for seed in 0 1 2; do
    for spec in "sustained:ppo-sustained-bc-${train_job}_${seed}.out" \
                "decay:ppo-both-yaw-62909317_${seed}.out"; do
        label=${spec%%:*}
        log=${spec#*:}
        mapfile -t matches < <(sed -n 's/^RUN_DIR=//p' "$log")
        [[ ${#matches[@]} -eq 1 && -n "${matches[0]}" ]] || {
            echo "Expected exactly one RUN_DIR in $log" >&2; exit 1;
        }
        run=${matches[0]}
        for artifact in final_model.zip vecnormalize.pkl config.yaml; do
            [[ -s "$run/$artifact" ]] || { echo "Missing evaluation input: $run/$artifact" >&2; exit 1; }
        done
        runs+=("${label}_s${seed}=$run")
    done
done
for path in \
    project-files/evaluation/stack_dev_both_sustained_bc_v1.json \
    project-files/evaluation/stack_test_both_sustained_bc_v1.json; do
    [[ -s "$path" ]] || { echo "Missing evaluation set: $path" >&2; exit 1; }
    git ls-files --error-unmatch "$path" >/dev/null || {
        echo "Evaluation set must be committed before evaluation: $path" >&2; exit 1;
    }
done
if [[ "${SUSTAINED_BC_INIT_ONLY:-0}" == 1 ]]; then
    echo "SUSTAINED_BC_EVAL_LAUNCH_INIT=PASS train_job=$train_job policies=${#runs[@]}"
    exit 0
fi

module load PyTorch-bundle/2.1.2-foss-2023a-CUDA-12.1.1
module load Mesa/23.1.4-GCCcore-12.3.0
unset PYTHONHOME PYTHONUSERBASE
source .venv-aloha/bin/activate
source project-files/scripts/diagnostic_environment.sh
filter_diagnostic_pythonpath
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
python project-files/scripts/check_diagnostic_runtime.py
python project-files/scripts/validate_sustained_bc_inputs.py --phase evaluation --train-job "$train_job"
python project-files/scripts/validate_sustained_bc_eval_sets.py \
    --development project-files/evaluation/stack_dev_both_sustained_bc_v1.json \
    --test project-files/evaluation/stack_test_both_sustained_bc_v1.json

dev_archive="results/sustained-bc-development-${SLURM_JOB_ID}"
python project-files/scripts/evaluate_final_test.py \
    --eval-set project-files/evaluation/stack_dev_both_sustained_bc_v1.json \
    --output-dir "$dev_archive" "${runs[@]}"
test_archive="results/sustained-bc-locked-test-${SLURM_JOB_ID}"
sha256sum project-files/evaluation/stack_test_both_sustained_bc_v1.json
python project-files/scripts/evaluate_final_test.py \
    --eval-set project-files/evaluation/stack_test_both_sustained_bc_v1.json \
    --output-dir "$test_archive" "${runs[@]}"
python project-files/scripts/analyze_sustained_bc_comparison.py \
    --eval-dir "$test_archive" \
    --eval-set project-files/evaluation/stack_test_both_sustained_bc_v1.json
echo "SUSTAINED_BC_EVALUATION=PASS development=$dev_archive locked_test=$test_archive"
