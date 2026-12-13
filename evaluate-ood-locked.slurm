#!/bin/bash -l
# CPU-only locked OOD evaluation. The evaluation is gated by a preflight
# job dependency and repeats critical checks immediately before any episodes.
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --partition=batch
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=24:00:00
#SBATCH --job-name=ood-lock-eval
#SBATCH --output=slurm-ood-lock-evaluation-%j.out
set -euo pipefail
cd "${VSC_DATA:?VSC_DATA is not set}/deep_learning/project"
DEV_ANALYSIS="${1:-results/ood-generalization-development-63038307/analysis.json}"
PREFLIGHT_JOB="${2:?preflight Slurm job ID is required}"
DATA_DIR=project-files/evaluation/ood-generalization-v1
PREFLIGHT_DIR="results/ood-generalization-locked-preflight-${PREFLIGHT_JOB}"
RUN_CHECK_DIR="results/ood-generalization-locked-runcheck-${SLURM_JOB_ID:?SLURM_JOB_ID is not set}"
OUTPUT_DIR="results/ood-generalization-locked-${SLURM_JOB_ID}"
unset SLURM_GET_USER_ENV SLURM_EXPORT_ENV PYTHONHOME PYTHONUSERBASE
module load PyTorch-bundle/2.1.2-foss-2023a-CUDA-12.1.1
module load Mesa/23.1.4-GCCcore-12.3.0
source .venv-aloha/bin/activate
source project-files/scripts/diagnostic_environment.sh
filter_diagnostic_pythonpath
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1

test "$(git branch --show-current)" = improving
git merge-base --is-ancestor bee418e HEAD
git diff --quiet HEAD -- project-files run-ood-locked-pipeline.sh preflight-ood-locked.slurm \
  evaluate-ood-locked.slurm preflight-ood-generalization.sh
test -f "$DEV_ANALYSIS"
test -f "$PREFLIGHT_DIR/PREFLIGHT_PASS"
grep -qx 'OOD_LOCKED_PREFLIGHT=PASS' "$PREFLIGHT_DIR/PREFLIGHT_PASS"
test ! -e "$OUTPUT_DIR"
mkdir -p "$RUN_CHECK_DIR"
exec > >(tee -a "$RUN_CHECK_DIR/job.log") 2>&1

printf 'EVALUATION_COMMIT=%s\nPREFLIGHT_JOB=%s\n' "$(git rev-parse HEAD)" "$PREFLIGHT_JOB" \
  | tee "$RUN_CHECK_DIR/manifest.txt"
for script in run-ood-locked-pipeline.sh preflight-ood-locked.slurm evaluate-ood-locked.slurm \
  preflight-ood-generalization.sh prepare-ood-generalization.sh evaluate-ood-generalization.slurm; do
  bash -n "$script"
done
echo 'BASH_SYNTAX=PASS'
python project-files/scripts/check_diagnostic_runtime.py
python -m pip check
python -m unittest discover -s project-files/tests -p 'test_ood_generalization.py' -v \
  2>&1 | tee "$RUN_CHECK_DIR/ood-regression-tests.log"
python project-files/scripts/validate_ood_generalization.py inputs --repo-root "$PWD" \
  --data-dir "$DATA_DIR" --development-analysis "$DEV_ANALYSIS" \
  2>&1 | tee "$RUN_CHECK_DIR/input-validation.log"
sha256sum "$DEV_ANALYSIS" experiments/manifests/actor-lr-ramp400-checkpoint-provenance.json \
  project-files/evaluation/ood-generalization-v1/ood_development_{reference,position_only,yaw_symmetry_only,combined}_v1.json \
  project-files/evaluation/ood-generalization-v1/ood_locked_{reference,position_only,yaw_symmetry_only,combined}_v1.json \
  | tee -a "$RUN_CHECK_DIR/manifest.txt"

cp "$PREFLIGHT_DIR/manifest.txt" "$RUN_CHECK_DIR/preflight-manifest.txt"
python project-files/scripts/ood_generalization.py evaluate --split locked \
  --data-dir "$DATA_DIR" --output-dir "$OUTPUT_DIR" --development-analysis "$DEV_ANALYSIS"
python project-files/scripts/validate_ood_generalization.py archive --archive "$OUTPUT_DIR" \
  --split locked --data-dir "$DATA_DIR"
python project-files/scripts/ood_generalization.py analyze --archive "$OUTPUT_DIR" --split locked \
  --output "$OUTPUT_DIR/analysis.json"
python project-files/scripts/summarize_ood_analysis.py --analysis "$OUTPUT_DIR/analysis.json" \
  --output "$OUTPUT_DIR/analysis-summary.md"
cat > "$OUTPUT_DIR/pipeline-metadata.txt" <<EOF
LOCKED_JOB_ID=$SLURM_JOB_ID
PREFLIGHT_JOB_ID=$PREFLIGHT_JOB
COMMIT=$(git rev-parse HEAD)
DEVELOPMENT_ANALYSIS=$DEV_ANALYSIS
DEVELOPMENT_ANALYSIS_SHA256=$(sha256sum "$DEV_ANALYSIS" | awk '{print $1}')
PROVENANCE_SHA256=$(sha256sum experiments/manifests/actor-lr-ramp400-checkpoint-provenance.json | awk '{print $1}')
EOF
printf 'LOCKED_OOD_PIPELINE=PASS\n' > "$OUTPUT_DIR/LOCKED_OOD_VALIDATION_PASS"
echo "OOD_LOCKED_ARCHIVE=$OUTPUT_DIR"
echo "OOD_LOCKED_SUMMARY=$OUTPUT_DIR/analysis-summary.md"
