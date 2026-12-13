#!/bin/bash -l
#SBATCH --job-name=bc-gripper-snap
#SBATCH --clusters=wice
#SBATCH --partition=batch
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:20:00
#SBATCH --output=bc-gripper-snap-%j.out
#SBATCH --error=bc-gripper-snap-%j.err

# Paired evaluation-time diagnostic: same final imitation policies, same 50 poses,
# control vs gripper command snapped to +-1. No training; source runs are untouched.
# Usage: sbatch evaluate-gripper-snap.slurm 62740395
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
training_job=${1:?Pass the completed BC array job number}
[[ "$training_job" =~ ^[0-9]+$ ]]
module load PyTorch-bundle/2.1.2-foss-2023a-CUDA-12.1.1
module load Mesa/23.1.4-GCCcore-12.3.0
source .venv-aloha/bin/activate
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1

archive="results/imitation-${training_job}-gripper-snap-${SLURM_JOB_ID}"
test ! -e "$archive"
mkdir -p "$archive"
for seed in 0 1 2; do
    run_dir=$(sed -n 's/^RUN_DIR=//p' "stack-bc-${training_job}_${seed}.out" | head -n 1)
    test -n "$run_dir"
    test -f "$run_dir/final_model.zip"
    test -f "$run_dir/evaluation.json"
    echo "=== BC SEED $seed TRAINING_JOB $training_job ==="
    python project-files/agents/evaluate_gripper_snap.py "$run_dir" \
        --output "$archive/seed${seed}.json"
done
echo "ARCHIVE_DIR=$archive"
