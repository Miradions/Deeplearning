#!/bin/bash -l
# Diagnostic only: evaluate original BC and both PPO variants on the already-used
# zero-yaw 200-pose set from job 62920697. No training occurs in this job.
#SBATCH --job-name=eval-bc-retention-diag
#SBATCH --clusters=wice
#SBATCH --partition=batch
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=03:00:00
#SBATCH --output=eval-ppo-bc-retention-bc-diagnostic-%j.out
#SBATCH --error=eval-ppo-bc-retention-bc-diagnostic-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
test -f project-files/evaluation/stack_test_both_retention_v1.json
module load PyTorch-bundle/2.1.2-foss-2023a-CUDA-12.1.1
module load Mesa/23.1.4-GCCcore-12.3.0
source .venv-aloha/bin/activate
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1

runs=()
for seed in 0 1 2; do
  bc=$(sed -n 's/^RUN_DIR=//p' "stack-bc-62909316_${seed}.out" | head -n 1)
  decay=$(sed -n 's/^RUN_DIR=//p' "ppo-both-yaw-62909318_${seed}.out" | head -n 1)
  persistent=$(sed -n 's/^RUN_DIR=//p' "ppo-bc-retention-62920696_${seed}.out" | head -n 1)
  test -n "$bc" -a -n "$decay" -a -n "$persistent"
  for run in "$bc" "$decay" "$persistent"; do
    for artifact in final_model.zip vecnormalize.pkl config.yaml; do
      test -f "$run/$artifact"
    done
  done
  runs+=("bc_s${seed}=$bc" "decay_s${seed}=$decay" "persistent_s${seed}=$persistent")
done

out="results/ppo-bc-retention-bc-diagnostic-${SLURM_JOB_ID}"
python project-files/scripts/evaluate_final_test.py \
  --eval-set project-files/evaluation/stack_test_both_retention_v1.json \
  --output-dir "$out" "${runs[@]}"
python project-files/scripts/summarize_policy_diagnostic.py "$out"
echo "DIAGNOSTIC_RESULTS=$out"
