#!/bin/bash -l
#SBATCH --job-name=policy-audit
#SBATCH --clusters=wice
#SBATCH --partition=batch
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:20:00
#SBATCH --output=policy-audit-%j.out
#SBATCH --error=policy-audit-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the project root}"
module load PyTorch-bundle/2.1.2-foss-2023a-CUDA-12.1.1
module load Mesa/23.1.4-GCCcore-12.3.0
source .venv-aloha/bin/activate
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1

# These defaults audit the latest KL-threshold runs, using matching best pairs.
# To choose other runs: sbatch audit-policies.slurm JOB:SEED JOB:SEED
if (( $# == 0 )); then
    set -- 62733307:0 62733308:2
fi
rotation_set=project-files/evaluation/rotation_only_v1.json
test -f "$rotation_set"
for pair in "$@"; do
    job=${pair%:*}
    seed=${pair#*:}
    run_dir=$(sed -n 's/^RUN_DIR=//p' "slurm-aloha-ppo-${job}_${seed}.out" | head -n 1)
    test -n "$run_dir"
    test -f "$run_dir/best_model.zip"
    test -f "$run_dir/best_vecnormalize.pkl"
    echo "=== SEED $seed SOURCE_JOB $job CHECKPOINT best ==="
    python project-files/agents/audit_policy.py "$run_dir" \
        --best --rotation-set "$rotation_set"
done
