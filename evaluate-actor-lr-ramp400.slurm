#!/bin/bash -l
#SBATCH --job-name=eval-actor-lr-ramp400
#SBATCH --clusters=wice
#SBATCH --partition=batch
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=eval-actor-lr-ramp400-%j.out
#SBATCH --error=eval-actor-lr-ramp400-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
train_job=${1:?Pass completed actor-LR-ramp-400 array master job ID}
[[ "$train_job" =~ ^[0-9]+$ ]]

runs=()
curves=()
for seed in 0 1 2; do
    for arm in ramp400 sustained; do
        if [[ "$arm" == ramp400 ]]; then log="ppo-actor-lr-ramp400-${train_job}_${seed}.out"
        else log="ppo-sustained-bc-63006616_${seed}.out"; fi
        mapfile -t matches < <(sed -n 's/^RUN_DIR=//p' "$log")
        [[ ${#matches[@]} -eq 1 && -n "${matches[0]}" ]] || {
            echo "Expected exactly one RUN_DIR in $log" >&2; exit 1;
        }
        run=${matches[0]}
        for artifact in final_model.zip vecnormalize.pkl config.yaml; do
            [[ -s "$run/$artifact" ]] || { echo "Missing evaluation input: $run/$artifact" >&2; exit 1; }
        done
        runs+=("${arm}_s${seed}=$run")
        curves+=("${arm}_s${seed}=$run")
    done
done
for path in \
    project-files/evaluation/stack_dev_both_yaw_actor_ramp400_v1.json \
    project-files/evaluation/stack_test_both_yaw_actor_ramp400_v1.json; do
    git ls-files --error-unmatch "$path" >/dev/null || {
        echo "Evaluation set must be committed before evaluation: $path" >&2; exit 1;
    }
done

if [[ "${ACTOR_LR_RAMP400_INIT_ONLY:-0}" == 1 ]]; then
    echo "ACTOR_LR_RAMP400_EVAL_LAUNCH_INIT=PASS train_job=$train_job policies=${#runs[@]}"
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
python project-files/scripts/validate_actor_lr_ramp400_eval_sets.py \
    --development project-files/evaluation/stack_dev_both_yaw_actor_ramp400_v1.json \
    --test project-files/evaluation/stack_test_both_yaw_actor_ramp400_v1.json
python project-files/scripts/validate_actor_lr_ramp400_inputs.py \
    --phase evaluation --train-job "$train_job"
python project-files/scripts/collect_actor_lr_ramp400_provenance.py \
    --train-job "$train_job" \
    --output "results/actor-lr-ramp400-provenance-evaluation-${SLURM_JOB_ID}.json"

dev_archive="results/actor-lr-ramp400-development-${SLURM_JOB_ID}"
python project-files/scripts/evaluate_final_test.py \
    --eval-set project-files/evaluation/stack_dev_both_yaw_actor_ramp400_v1.json \
    --output-dir "$dev_archive" "${runs[@]}"
test_archive="results/actor-lr-ramp400-locked-test-${SLURM_JOB_ID}"
sha256sum project-files/evaluation/stack_test_both_yaw_actor_ramp400_v1.json
python project-files/scripts/evaluate_final_test.py \
    --eval-set project-files/evaluation/stack_test_both_yaw_actor_ramp400_v1.json \
    --output-dir "$test_archive" "${runs[@]}"
python project-files/scripts/analyze_actor_lr_ramp400.py \
    --eval-dir "$test_archive" --eval-set project-files/evaluation/stack_test_both_yaw_actor_ramp400_v1.json \
    --development-dir "$dev_archive" \
    --development-set project-files/evaluation/stack_dev_both_yaw_actor_ramp400_v1.json \
    "${curves[@]}"
echo "ACTOR_LR_RAMP400_EVALUATION=PASS development=$dev_archive locked_test=$test_archive"
