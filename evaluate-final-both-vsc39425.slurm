#!/bin/bash -l
# Evaluate the three fresh final checkpoints on the new locked test set.
# The historical 99% seed-1 score is context only; the checkpoint is not assumed available.
#SBATCH --job-name=test-both-new
#SBATCH --clusters=wice
#SBATCH --partition=batch
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=02:00:00
#SBATCH --output=test-both-new-%j.out
#SBATCH --error=test-both-new-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the project root under vsc39425}"
ppo_job=${1:?Pass the new gradual PPO array job ID}
[[ "$ppo_job" =~ ^[0-9]+$ ]]
module load PyTorch-bundle/2.1.2-foss-2023a-CUDA-12.1.1
module load Mesa/23.1.4-GCCcore-12.3.0
source .venv-aloha/bin/activate
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1
runs=()
for seed in 0 1 2; do
    run=$(sed -n 's/^RUN_DIR=//p' "ppo-gradual-${ppo_job}_${seed}.out" | head -n 1)
    test -f "$run/final_model.zip"
    test -f "$run/vecnormalize.pkl"
    runs+=("fresh_both_s${seed}=$run")
done
archive="results/final-test-both-vsc39425-${SLURM_JOB_ID}"
test ! -e "$archive"
sha256sum project-files/evaluation/stack_test_both_vsc39425_v1.json
python project-files/scripts/evaluate_final_test.py \
    --eval-set project-files/evaluation/stack_test_both_vsc39425_v1.json \
    --output-dir "$archive" "${runs[@]}"
echo "ARCHIVE_DIR=$archive"
