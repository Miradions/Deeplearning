#!/bin/bash -l
# Evaluation only: unchanged, provenance-checked ramp400 seed1; no training.
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --partition=batch
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --job-name=three-cubes
#SBATCH --output=slurm-three-cubes-%j.out
set -euo pipefail
cd "${VSC_DATA:?VSC_DATA is not set}/deep_learning/project"
unset SLURM_GET_USER_ENV SLURM_EXPORT_ENV PYTHONHOME PYTHONUSERBASE
module load PyTorch-bundle/2.1.2-foss-2023a-CUDA-12.1.1
module load Mesa/23.1.4-GCCcore-12.3.0
source .venv-aloha/bin/activate
source project-files/scripts/diagnostic_environment.sh
filter_diagnostic_pythonpath
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
OUTPUT="results/three-cube-diagnostic-${SLURM_JOB_ID:?SLURM_JOB_ID is not set}"
test ! -e "$OUTPUT"
git diff --quiet HEAD -- project-files/environments project-files/scripts/evaluate_three_cubes.py \
  project-files/tests/test_three_cube_diagnostic.py project-files/evaluation/three_cube_diagnostic_v1.json \
  docs/three-cube-diagnostic.md evaluate-three-cubes.slurm
python project-files/scripts/check_diagnostic_runtime.py
python -m pip check
python -m unittest discover -s project-files/tests -p test_three_cube_diagnostic.py -v
python -m unittest discover -s project-files/tests -p test_inference.py -v
# Hash-check and load the trained checkpoint before any evaluation outputs are created.
python -c 'from scripts.evaluate_three_cubes import resolve_policy, PROVENANCE; print(resolve_policy(PROVENANCE))'
python project-files/scripts/evaluate_three_cubes.py --actor expert --output-dir "$OUTPUT/expert"
python project-files/scripts/evaluate_three_cubes.py --actor policy --output-dir "$OUTPUT/policy"
git rev-parse HEAD > "$OUTPUT/commit.txt"
sha256sum project-files/evaluation/three_cube_diagnostic_v1.json \
  results/actor-lr-ramp400-provenance-evaluation-63025330.json > "$OUTPUT/inputs.sha256"
echo "THREE_CUBE_DIAGNOSTIC=PASS archive=$OUTPUT"
