#!/bin/bash -l
#SBATCH --job-name=ppo-actor-lr-ramp400
#SBATCH --clusters=wice
#SBATCH --partition=batch
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=06:00:00
#SBATCH --signal=B:TERM@120
#SBATCH --array=0-2
#SBATCH --output=ppo-actor-lr-ramp400-%A_%a.out
#SBATCH --error=ppo-actor-lr-ramp400-%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
seed=${SLURM_ARRAY_TASK_ID:?Use the 0-2 job array}
bc_log="stack-bc-62909315_${seed}.out"
comparator_log="ppo-sustained-bc-63006616_${seed}.out"
read_run_dir() {
    local log=$1
    local -a matches=()
    [[ -s "$log" ]] || { echo "Missing tracked run log: $log" >&2; return 1; }
    mapfile -t matches < <(sed -n 's/^RUN_DIR=//p' "$log")
    [[ ${#matches[@]} -eq 1 && -n "${matches[0]}" ]] || {
        echo "Expected exactly one RUN_DIR in $log" >&2; return 1;
    }
    [[ -d "${matches[0]}" ]] || { echo "Run directory unavailable: ${matches[0]}" >&2; return 1; }
    printf '%s\n' "${matches[0]}"
}
bc_run=$(read_run_dir "$bc_log")
comparator_run=$(read_run_dir "$comparator_log")
for artifact in final_model.zip vecnormalize.pkl config.yaml evaluation.json metadata.json eval_set.json; do
    [[ -s "$bc_run/$artifact" ]] || { echo "Missing BC artifact: $bc_run/$artifact" >&2; exit 1; }
done
for artifact in final_model.zip vecnormalize.pkl config.yaml metadata.json summary.json eval_set.json eval_log.csv; do
    [[ -s "$comparator_run/$artifact" ]] || { echo "Missing sustained comparator artifact: $comparator_run/$artifact" >&2; exit 1; }
done
for path in \
    project-files/evaluation/stack_dev_both_yaw_actor_ramp400_v1.json \
    project-files/evaluation/stack_test_both_yaw_actor_ramp400_v1.json; do
    git ls-files --error-unmatch "$path" >/dev/null || {
        echo "Evaluation set must be committed before training: $path" >&2; exit 1;
    }
done
if [[ "${ACTOR_LR_RAMP400_INIT_ONLY:-0}" == 1 ]]; then
    echo "ACTOR_LR_RAMP400_TRAIN_LAUNCH_INIT=PASS seed=$seed bc_run=$bc_run comparator_run=$comparator_run"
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
python project-files/scripts/validate_actor_lr_ramp400_inputs.py --phase training
echo "ACTOR_LR_RAMP400 seed=$seed source_bc=$bc_run matched_sustained_63006616=$comparator_run"
exec python project-files/agents/train_ppo_from_bc.py \
    --bc-run "$bc_run" --seed "$seed" --total-timesteps 5120000 \
    --init-std 0.3 --critic-warmup-rollouts 100 --actor-lr-ramp-rollouts 400 \
    --bc-coef 1.0 --bc-decay 1.0 --bc-batch-size 256
