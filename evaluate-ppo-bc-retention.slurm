#!/bin/bash -l
#SBATCH --job-name=eval-bc-retention
#SBATCH --clusters=wice
#SBATCH --partition=batch
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=03:00:00
#SBATCH --output=eval-ppo-bc-retention-%j.out
#SBATCH --error=eval-ppo-bc-retention-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
retention_job=${1:?Pass persistent-loss PPO array job ID}
[[ "$retention_job" =~ ^[0-9]+$ ]]
test -f project-files/evaluation/stack_test_both_retention_v1.json
module load PyTorch-bundle/2.1.2-foss-2023a-CUDA-12.1.1
module load Mesa/23.1.4-GCCcore-12.3.0
source .venv-aloha/bin/activate
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
runs=()
for seed in 0 1 2; do
  baseline=$(sed -n 's/^RUN_DIR=//p' "ppo-both-yaw-62909318_${seed}.out" | head -n 1)
  intervention=$(sed -n 's/^RUN_DIR=//p' "ppo-bc-retention-${retention_job}_${seed}.out" | head -n 1)
  test -n "$baseline" -a -n "$intervention"
  runs+=("decay_s${seed}=$baseline" "persistent_s${seed}=$intervention")
done
out="results/ppo-bc-retention-diagnostic-${SLURM_JOB_ID}"
exec python project-files/scripts/evaluate_final_test.py \
  --eval-set project-files/evaluation/stack_test_both_retention_v1.json \
  --output-dir "$out" "${runs[@]}"
