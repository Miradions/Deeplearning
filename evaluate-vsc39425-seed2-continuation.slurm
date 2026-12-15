#!/bin/bash -l
# Compare preserved seed-2 baseline and its continuation on a newly locked test set.
# Usage: sbatch evaluate-vsc39425-seed2-continuation.slurm CONTINUATION_ARRAY_JOB
#SBATCH --job-name=test-both-s2-continue
#SBATCH --clusters=wice
#SBATCH --partition=batch
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=02:00:00
#SBATCH --output=test-both-s2-continue-%j.out
#SBATCH --error=test-both-s2-continue-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the project root under vsc39425}"
continuation_job=${1:?Pass the new continuation array job number}
[[ "$continuation_job" =~ ^[0-9]+$ ]]
eval_set=project-files/evaluation/stack_test_both_vsc39425_continue_s2_v1.json
test -f "$eval_set"
expected_eval_sha=f97915327a86b303ea3418350f43620518618d0219d17ab0e70903c461655c8a
actual_eval_sha=$(sha256sum "$eval_set" | cut -d' ' -f1)
test "$actual_eval_sha" = "$expected_eval_sha"

module load PyTorch-bundle/2.1.2-foss-2023a-CUDA-12.1.1
module load Mesa/23.1.4-GCCcore-12.3.0
source .venv-aloha/bin/activate
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1

baseline=$(sed -n 's/^RUN_DIR=//p' ppo-gradual-62884078_2.out | head -n 1)
continued=$(sed -n 's/^RUN_DIR=//p' "ppo-continue-new-${continuation_job}_2.out" | head -n 1)
test -n "$baseline"
test -n "$continued"
for run in "$baseline" "$continued"; do
    test -f "$run/final_model.zip"
    test -f "$run/vecnormalize.pkl"
done

archive="results/final-test-both-vsc39425-seed2-continuation-${SLURM_JOB_ID}"
test ! -e "$archive"
sha256sum "$eval_set"
python project-files/scripts/evaluate_final_test.py \
    --eval-set "$eval_set" --output-dir "$archive" \
    "fresh_baseline_s2=$baseline" "fresh_continued_s2=$continued"
echo "ARCHIVE_DIR=$archive"
