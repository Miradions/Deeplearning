#!/bin/bash -l
#SBATCH --job-name=yaw-diag-smoke
#SBATCH --clusters=wice
#SBATCH --partition=batch
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=yaw-failure-smoke-%j.out
#SBATCH --error=yaw-failure-smoke-%j.err
set -euo pipefail

phase=working-directory
archive=
report_exit() {
    local status=$?
    trap - EXIT
    if [[ $status -eq 0 ]]; then
        echo "SMOKE_JSON=PASS job=${SLURM_JOB_ID} output=${archive}"
    else
        echo "SMOKE_JSON=FAIL job=${SLURM_JOB_ID} phase=${phase} exit_status=${status}" >&2
    fi
    exit "$status"
}
trap report_exit EXIT

cd "${SLURM_SUBMIT_DIR:?Submit from project root}"

phase=environment
module load PyTorch-bundle/2.1.2-foss-2023a-CUDA-12.1.1
module load Mesa/23.1.4-GCCcore-12.3.0
source .venv-aloha/bin/activate
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD/project-files${PYTHONPATH:+:$PYTHONPATH}"

phase=pose-set
eval_set=project-files/evaluation/stack_yaw_diagnostic_pairs_v1.json
expected_sha256=9f8e80b9260f65ffd7c83626cf94e2bfb6cb34bcaec72fab364c8322ac9b35a3
[[ -s "$eval_set" ]] || { echo "Missing locked pose set: $eval_set" >&2; exit 1; }
actual_sha256=$(sha256sum "$eval_set" | awk '{print $1}')
[[ "$actual_sha256" == "$expected_sha256" ]] || {
    echo "Pose-set SHA-256 mismatch: expected $expected_sha256, got $actual_sha256" >&2
    exit 1
}
echo "POSE_SET_SHA256=$actual_sha256"

phase=checkpoint
log=stack-bc-62909315_0.out
[[ -s "$log" ]] || { echo "Missing checkpoint run log: $log" >&2; exit 1; }
mapfile -t run_dirs < <(sed -n 's/^RUN_DIR=//p' "$log")
[[ ${#run_dirs[@]} -eq 1 && -n "${run_dirs[0]}" ]] || {
    echo "Expected exactly one RUN_DIR in $log" >&2
    exit 1
}
run_dir=${run_dirs[0]}
[[ -d "$run_dir" ]] || { echo "Checkpoint run directory unavailable: $run_dir" >&2; exit 1; }
for artifact in config.yaml metadata.json final_model.zip vecnormalize.pkl; do
    [[ -s "$run_dir/$artifact" ]] || {
        echo "Missing or empty checkpoint artifact: $run_dir/$artifact" >&2
        exit 1
    }
done
echo "CHECKPOINT_ARTIFACTS=PASS label=yaw_bc_s0"

phase=smoke-evaluation
archive="results/yaw-failure-diagnostic-smoke-${SLURM_JOB_ID}"
[[ ! -e "$archive" ]] || { echo "Refusing to overwrite smoke output: $archive" >&2; exit 1; }
python project-files/scripts/yaw_failure_diagnostic.py smoke \
    --eval-set "$eval_set" \
    --expected-sha256 "$expected_sha256" \
    --output-dir "$archive" \
    --run "yaw_bc_s0=$run_dir"

phase=json-validation
python - "$archive" "$expected_sha256" "$run_dir" <<'PY'
import json
import math
import sys
from pathlib import Path

output_dir = Path(sys.argv[1]).resolve()
expected_hash = sys.argv[2]
run_dir = Path(sys.argv[3]).resolve()
policy_path = output_dir / 'yaw_bc_s0.json'
summary_path = output_dir / 'summary.json'

def require(condition, message):
    if not condition:
        raise SystemExit(f'Smoke JSON validation failed: {message}')

require(policy_path.is_file() and policy_path.stat().st_size > 0,
        f'missing or empty {policy_path}')
require(summary_path.is_file() and summary_path.stat().st_size > 0,
        f'missing or empty {summary_path}')
with policy_path.open(encoding='utf-8') as stream:
    policy = json.load(stream)
with summary_path.open(encoding='utf-8') as stream:
    summary = json.load(stream)

require(summary.get('smoke_test') is True, 'summary is not marked as a smoke test')
require(summary.get('policy') == 'yaw_bc_s0', 'unexpected summary policy label')
require(summary.get('episodes_run') == 2, 'expected exactly two paired episodes')
require(summary.get('eval_set_sha256') == expected_hash, 'summary pose-set hash mismatch')
require(policy.get('eval_set_sha256') == expected_hash, 'policy pose-set hash mismatch')
require(Path(policy.get('checkpoint', '')).resolve() == run_dir / 'final_model.zip',
        'policy checkpoint path mismatch')
require(Path(policy.get('normalization', '')).resolve() == run_dir / 'vecnormalize.pkl',
        'policy normalizer path mismatch')
episodes = policy.get('episodes')
require(isinstance(episodes, list) and len(episodes) == 2,
        'policy JSON must contain exactly two episodes')
require({row.get('condition') for row in episodes} == {'zero_yaw', 'random_yaw'},
        'policy JSON does not contain both paired yaw conditions')
require(all(isinstance(row.get('success'), bool) for row in episodes),
        'episode success values are missing or invalid')
require(summary.get('successes') == sum(row['success'] for row in episodes),
        'summary success count does not match episode records')

normalization = policy.get('normalization_diagnostics')
require(isinstance(normalization, dict), 'normalization diagnostics are missing')
count = normalization.get('observation_count')
require(isinstance(count, (int, float)) and math.isfinite(count) and count > 0,
        'normalizer observation count is invalid')
for key in ('quaternion_mean', 'quaternion_std'):
    values = normalization.get(key)
    require(isinstance(values, list) and len(values) == 4
            and all(isinstance(value, (int, float)) and math.isfinite(value) for value in values),
            f'{key} must contain four finite values')
require(isinstance(normalization.get('quaternion_preclip'), dict),
        'quaternion clipping diagnostics are missing')
require(summary.get('normalization_diagnostics') == normalization,
        'summary normalization diagnostics differ from policy JSON')
require(Path(summary.get('policy_output', '')).resolve() == policy_path,
        'summary policy output path mismatch')
print('JSON_VALIDATION=PASS files=2 episodes=2 normalizer=verified')
PY

phase=complete
