#!/bin/bash -l
#SBATCH --job-name=yaw-diag-smoke
#SBATCH --clusters=wice
#SBATCH --partition=batch
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --export=ALL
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
unset PYTHONHOME PYTHONUSERBASE
source .venv-aloha/bin/activate
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
source project-files/scripts/diagnostic_environment.sh
filter_diagnostic_pythonpath
python project-files/scripts/check_diagnostic_runtime.py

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
run_from_log() {
    local label=$1
    local log=$2
    local -a run_dirs=()
    [[ -s "$log" ]] || { echo "Missing checkpoint run log: $log" >&2; exit 1; }
    mapfile -t run_dirs < <(sed -n 's/^RUN_DIR=//p' "$log")
    [[ ${#run_dirs[@]} -eq 1 && -n "${run_dirs[0]}" ]] || {
        echo "Expected exactly one RUN_DIR in $log" >&2
        exit 1
    }
    local run_dir=${run_dirs[0]}
    [[ -d "$run_dir" ]] || {
        echo "$label checkpoint run directory unavailable: $run_dir" >&2
        exit 1
    }
    local artifact
    for artifact in config.yaml metadata.json final_model.zip vecnormalize.pkl; do
        [[ -s "$run_dir/$artifact" ]] || {
            echo "$label missing or empty checkpoint artifact: $run_dir/$artifact" >&2
            exit 1
        }
    done
    printf '%s\n' "$run_dir"
}

bc_run_dir=$(run_from_log yaw_bc_s0 stack-bc-62909315_0.out)
ppo_run_dir=$(run_from_log yaw_ppo_s0 ppo-both-yaw-62909317_0.out)
echo "CHECKPOINT_ARTIFACTS=PASS labels=yaw_bc_s0,yaw_ppo_s0"

phase=smoke-evaluation
archive="results/yaw-failure-diagnostic-smoke-${SLURM_JOB_ID}"
[[ ! -e "$archive" ]] || { echo "Refusing to overwrite smoke output: $archive" >&2; exit 1; }
python project-files/scripts/yaw_failure_diagnostic.py smoke \
    --eval-set "$eval_set" \
    --expected-sha256 "$expected_sha256" \
    --output-dir "$archive" \
    --run "yaw_bc_s0=$bc_run_dir" \
    --run "yaw_ppo_s0=$ppo_run_dir"

phase=json-validation
python - "$archive" "$expected_sha256" "$bc_run_dir" "$ppo_run_dir" <<'PY'
import json
import math
import sys
from pathlib import Path

output_dir = Path(sys.argv[1]).resolve()
expected_hash = sys.argv[2]
run_dirs = {
    'yaw_bc_s0': Path(sys.argv[3]).resolve(),
    'yaw_ppo_s0': Path(sys.argv[4]).resolve(),
}
summary_path = output_dir / 'summary.json'

def require(condition, message):
    if not condition:
        raise SystemExit(f'Smoke JSON validation failed: {message}')

require(summary_path.is_file() and summary_path.stat().st_size > 0,
        f'missing or empty {summary_path}')
with summary_path.open(encoding='utf-8') as stream:
    summary = json.load(stream)

require(summary.get('smoke_test') is True, 'summary is not marked as a smoke test')
require(summary.get('eval_set_sha256') == expected_hash, 'summary pose-set hash mismatch')
policies = summary.get('policies')
require(isinstance(policies, dict) and set(policies) == set(run_dirs),
        'summary must contain both BC and PPO smoke policies')
require(summary.get('episodes_run') == 4, 'expected four total paired episodes')
total_successes = 0
for label, run_dir in run_dirs.items():
    policy_path = output_dir / f'{label}.json'
    require(policy_path.is_file() and policy_path.stat().st_size > 0,
            f'missing or empty {policy_path}')
    with policy_path.open(encoding='utf-8') as stream:
        policy = json.load(stream)
    require(policy.get('eval_set_sha256') == expected_hash,
            f'{label} pose-set hash mismatch')
    require(Path(policy.get('checkpoint', '')).resolve() == run_dir / 'final_model.zip',
            f'{label} checkpoint path mismatch')
    require(Path(policy.get('normalization', '')).resolve() == run_dir / 'vecnormalize.pkl',
            f'{label} normalizer path mismatch')
    episodes = policy.get('episodes')
    require(isinstance(episodes, list) and len(episodes) == 2,
            f'{label} must contain exactly two paired episodes')
    require({row.get('condition') for row in episodes} == {'zero_yaw', 'random_yaw'},
            f'{label} output is missing one yaw condition')
    require(all(isinstance(row.get('success'), bool) for row in episodes),
            f'{label} episode success values are invalid')
    policy_summary = policies[label]
    require(policy_summary.get('episodes_run') == 2,
            f'{label} summary must contain two episodes')
    require(policy_summary.get('successes') == sum(row['success'] for row in episodes),
            f'{label} summary success count does not match episode records')
    normalization = policy.get('normalization_diagnostics')
    require(isinstance(normalization, dict),
            f'{label} normalization diagnostics are missing')
    count = normalization.get('observation_count')
    require(isinstance(count, (int, float)) and math.isfinite(count) and count > 0,
            f'{label} normalizer observation count is invalid')
    for key in ('quaternion_mean', 'quaternion_std'):
        values = normalization.get(key)
        require(isinstance(values, list) and len(values) == 4
                and all(isinstance(value, (int, float)) and math.isfinite(value) for value in values),
                f'{label} {key} must contain four finite values')
    require(isinstance(normalization.get('quaternion_preclip'), dict),
            f'{label} quaternion clipping diagnostics are missing')
    require(policy_summary.get('normalization_diagnostics') == normalization,
            f'{label} summary normalization diagnostics mismatch')
    require(Path(policy_summary.get('policy_output', '')).resolve() == policy_path,
            f'{label} summary policy output path mismatch')
    total_successes += sum(row['success'] for row in episodes)
require(summary.get('successes') == total_successes,
        'combined summary success count does not match episode records')
print('JSON_VALIDATION=PASS files=3 policies=BC,PPO episodes=4 normalizers=verified')
PY

phase=complete
