#!/bin/bash -l
#SBATCH --job-name=bc-audit
#SBATCH --clusters=wice
#SBATCH --partition=batch
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:15:00
#SBATCH --output=bc-audit-%j.out
#SBATCH --error=bc-audit-%j.err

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

# New evidence directory for each audit; source checkpoints remain untouched.
archive="results/imitation-${training_job}-audit-${SLURM_JOB_ID}"
test ! -e "$archive"
mkdir -p "$archive"
for seed in 0 1 2; do
    log="stack-bc-${training_job}_${seed}.out"
    run_dir=$(sed -n 's/^RUN_DIR=//p' "$log" | head -n 1)
    test -n "$run_dir"
    test -f "$run_dir/final_model.zip"
    destination="$archive/seed${seed}"
    mkdir "$destination"
    cp "$run_dir/config.yaml" "$run_dir/metadata.json" "$run_dir/summary.json" \
        "$run_dir/bc_history.csv" "$run_dir/evaluation.json" \
        "$run_dir/eval_set.json" "$destination/"
    cp "$log" "$destination/slurm.out"
    cp "stack-bc-${training_job}_${seed}.err" "$destination/slurm.err"
    dataset_dir=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["dataset"])' "$run_dir/metadata.json")
    if [[ "$seed" == 0 ]]; then
        mkdir "$archive/demonstrations"
        cp "$dataset_dir/metadata.json" "$dataset_dir/config.yaml" \
            "$dataset_dir/development_set.json" "$archive/demonstrations/"
    fi
    echo "=== BC SEED $seed TRAINING_JOB $training_job ==="
    python project-files/agents/audit_bc_errors.py "$run_dir" \
        --output "$destination/teacher-action-errors.json"
    python project-files/agents/audit_policy.py "$run_dir" --trace-only --observation-shift \
        --rotation-set "$run_dir/eval_set.json" \
        --output-dir "$destination/policy-audit"
    python - "$destination" <<'PY'
import json
from pathlib import Path
import sys
root = Path(sys.argv[1])
original = json.loads((root / 'evaluation.json').read_text())['episodes']
traces = json.loads((root / 'policy-audit/report.json').read_text())['trace_episodes']
if [e['success'] for e in original] != [e['success'] for e in traces]:
    raise RuntimeError('Audit did not reproduce original per-pose successes; inspect before drawing conclusions')
print(f'REPRODUCED_SUCCESSES={sum(e["success"] for e in traces)}/{len(traces)}', flush=True)
PY
done
echo "ARCHIVE_DIR=$archive"
