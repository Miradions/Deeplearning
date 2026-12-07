#!/bin/bash -l
# CPU-only gate for the locked OOD evaluation; the dependent evaluation is
# submitted only with afterok by run-ood-locked-pipeline.sh.
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --partition=batch
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --job-name=ood-lock-preflight
#SBATCH --output=slurm-ood-lock-preflight-%j.out
set -euo pipefail
cd "${VSC_DATA:?VSC_DATA is not set}/deep_learning/project"
DEV_ANALYSIS="${1:-results/ood-generalization-development-63038307/analysis.json}"
DATA_DIR=project-files/evaluation/ood-generalization-v1
PREFLIGHT_DIR="results/ood-generalization-locked-preflight-${SLURM_JOB_ID:?SLURM_JOB_ID is not set}"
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
mkdir -p "$PREFLIGHT_DIR"
exec > >(tee -a "$PREFLIGHT_DIR/job.log") 2>&1

printf 'PREFLIGHT_COMMIT=%s\n' "$(git rev-parse HEAD)" | tee "$PREFLIGHT_DIR/manifest.txt"
printf 'DEVELOPMENT_ANALYSIS=%s\n' "$DEV_ANALYSIS" | tee -a "$PREFLIGHT_DIR/manifest.txt"
sha256sum "$DEV_ANALYSIS" experiments/manifests/actor-lr-ramp400-checkpoint-provenance.json \
  project-files/evaluation/ood-generalization-v1/ood_development_{reference,position_only,yaw_symmetry_only,combined}_v1.json \
  project-files/evaluation/ood-generalization-v1/ood_locked_{reference,position_only,yaw_symmetry_only,combined}_v1.json \
  | tee -a "$PREFLIGHT_DIR/manifest.txt"

for script in run-ood-locked-pipeline.sh preflight-ood-locked.slurm evaluate-ood-locked.slurm \
  preflight-ood-generalization.sh prepare-ood-generalization.sh evaluate-ood-generalization.slurm; do
  bash -n "$script"
done
echo 'BASH_SYNTAX=PASS'

python project-files/scripts/check_diagnostic_runtime.py
python -m pip check
python -m unittest discover -s project-files/tests -p 'test_ood_generalization.py' -v \
  2>&1 | tee "$PREFLIGHT_DIR/ood-regression-tests.log"
bash preflight-ood-generalization.sh "$DEV_ANALYSIS" \
  2>&1 | tee "$PREFLIGHT_DIR/full-ood-preflight.log"

printf 'OOD_LOCKED_PREFLIGHT=PASS\n' | tee "$PREFLIGHT_DIR/PREFLIGHT_PASS"
echo "OOD_PREFLIGHT_ARCHIVE=$PREFLIGHT_DIR"
