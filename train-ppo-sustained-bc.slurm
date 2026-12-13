#!/bin/bash -l
#SBATCH --job-name=ppo-sustained-bc
#SBATCH --clusters=wice
#SBATCH --partition=batch
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=06:00:00
#SBATCH --signal=B:TERM@120
#SBATCH --array=0-2
#SBATCH --output=ppo-sustained-bc-%A_%a.out
#SBATCH --error=ppo-sustained-bc-%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
seed=${SLURM_ARRAY_TASK_ID:?Use the 0-2 job array}
bc_log="stack-bc-62909315_${seed}.out"
baseline_log="ppo-both-yaw-62909317_${seed}.out"
read_run_dir() {
    local log=$1
    local -a matches=()
    [[ -s "$log" ]] || { echo "Missing source log: $log" >&2; return 1; }
    mapfile -t matches < <(sed -n 's/^RUN_DIR=//p' "$log")
    [[ ${#matches[@]} -eq 1 && -n "${matches[0]}" ]] || {
        echo "Expected exactly one RUN_DIR in $log" >&2; return 1;
    }
    [[ -d "${matches[0]}" ]] || { echo "Source run unavailable: ${matches[0]}" >&2; return 1; }
    printf '%s\n' "${matches[0]}"
}
bc_run=$(read_run_dir "$bc_log")
baseline_run=$(read_run_dir "$baseline_log")
for artifact in final_model.zip vecnormalize.pkl config.yaml evaluation.json metadata.json eval_set.json; do
    [[ -s "$bc_run/$artifact" ]] || { echo "Missing BC artifact: $bc_run/$artifact" >&2; exit 1; }
done
# PPO-from-BC does not produce evaluation.json. Its summary/metadata are used by the
# comprehensive provenance validator; the training consumer needs the saved source files.
for artifact in final_model.zip vecnormalize.pkl config.yaml metadata.json summary.json; do
    [[ -s "$baseline_run/$artifact" ]] || { echo "Missing paired baseline artifact: $baseline_run/$artifact" >&2; exit 1; }
done
for path in \
    project-files/evaluation/stack_dev_both_sustained_bc_v1.json \
    project-files/evaluation/stack_test_both_sustained_bc_v1.json; do
    git ls-files --error-unmatch "$path" >/dev/null || {
        echo "Evaluation set must be committed before training: $path" >&2; exit 1;
    }
done
if [[ "${SUSTAINED_BC_INIT_ONLY:-0}" == 1 ]]; then
    echo "SUSTAINED_BC_TRAIN_LAUNCH_INIT=PASS seed=$seed bc_run=$bc_run baseline_run=$baseline_run"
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
python project-files/scripts/validate_sustained_bc_inputs.py --phase training
sha256sum "$bc_run/final_model.zip" "$bc_run/vecnormalize.pkl" "$bc_run/config.yaml"
echo "SUSTAINED_BC seed=$seed source_bc=$bc_run matched_decay_baseline=$baseline_run"
exec python project-files/agents/train_ppo_from_bc.py \
    --bc-run "$bc_run" --seed "$seed" --total-timesteps 5120000 \
    --init-std 0.3 --critic-warmup-rollouts 100 --actor-lr-ramp-rollouts 100 \
    --bc-coef 1.0 --bc-decay 1.0 --bc-batch-size 256
