#!/bin/bash -l
#SBATCH --job-name=test-both-yaw
#SBATCH --clusters=wice
#SBATCH --partition=batch
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=03:00:00
#SBATCH --output=test-both-yaw-%j.out
#SBATCH --error=test-both-yaw-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
yaw_job=${1:?Pass yaw PPO array job ID}
zero_job=${2:?Pass zero-yaw PPO array job ID}
[[ "$yaw_job" =~ ^[0-9]+$ && "$zero_job" =~ ^[0-9]+$ ]]
module load PyTorch-bundle/2.1.2-foss-2023a-CUDA-12.1.1
module load Mesa/23.1.4-GCCcore-12.3.0
source .venv-aloha/bin/activate
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
runs=()
analysis_runs=()
for arm_job in "yaw:$yaw_job" "zero:$zero_job"; do
    arm=${arm_job%%:*}
    job=${arm_job#*:}
    for seed in 0 1 2; do
        run=$(sed -n 's/^RUN_DIR=//p' "ppo-both-yaw-${job}_${seed}.out" | head -n 1)
        test -f "$run/final_model.zip"
        runs+=("${arm}_seed${seed}=$run")
        analysis_runs+=("${arm}_seed${seed}=$run")
    done
done
archive="results/final-test-both-yaw-${SLURM_JOB_ID}"
sha256sum project-files/evaluation/stack_test_both_yaw_v1.json
python project-files/scripts/evaluate_final_test.py \
    --eval-set project-files/evaluation/stack_test_both_yaw_v1.json \
    --output-dir "$archive" "${runs[@]}"
python project-files/scripts/analyze_yaw_comparison.py --eval-dir "$archive" \
    --output "$archive/yaw_comparison_summary.json" "${analysis_runs[@]}"
echo "ARCHIVE_DIR=$archive"
