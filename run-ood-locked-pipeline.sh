#!/usr/bin/env bash
# Submit the locked OOD run with a hard afterok dependency on full preflight.
set -euo pipefail
cd "${VSC_DATA:?VSC_DATA is not set}/deep_learning/project"
DEV_ANALYSIS="${1:-results/ood-generalization-development-63038307/analysis.json}"
DATA_DIR=project-files/evaluation/ood-generalization-v1
unset SLURM_GET_USER_ENV SLURM_EXPORT_ENV

test "$(git branch --show-current)" = improving
git merge-base --is-ancestor bee418e HEAD
git diff --quiet HEAD -- project-files run-ood-locked-pipeline.sh preflight-ood-locked.slurm \
  evaluate-ood-locked.slurm preflight-ood-generalization.sh
test -f "$DEV_ANALYSIS"
for path in "$DATA_DIR/ood_locked_master_v1.json" \
  "$DATA_DIR/ood_locked_reference_v1.json" \
  "$DATA_DIR/ood_locked_position_only_v1.json" \
  "$DATA_DIR/ood_locked_yaw_symmetry_only_v1.json" \
  "$DATA_DIR/ood_locked_combined_v1.json"; do
  test -s "$path"
done
if find results -maxdepth 1 -type d -name 'ood-generalization-locked-[0-9]*' -print -quit | grep -q .; then
  echo 'A locked OOD archive already exists; refusing to consume the locked set again.' >&2
  exit 1
fi
if squeue --noheader --user="$USER" --name=ood-lock-preflight,ood-lock-eval | grep -q .; then
  echo 'An OOD locked pipeline is already queued or running; refusing to submit a duplicate.' >&2
  exit 1
fi

preflight_output=$(sbatch --parsable --export=ALL preflight-ood-locked.slurm "$DEV_ANALYSIS")
preflight_job=${preflight_output%%;*}
if [[ ! "$preflight_job" =~ ^[0-9]+$ ]]; then
  echo "Could not parse preflight job ID from sbatch output: $preflight_output" >&2
  exit 1
fi

evaluation_output=$(sbatch --parsable --export=ALL --dependency="afterok:${preflight_job}" \
  evaluate-ood-locked.slurm "$DEV_ANALYSIS" "$preflight_job")
evaluation_job=${evaluation_output%%;*}
if [[ ! "$evaluation_job" =~ ^[0-9]+$ ]]; then
  echo "Could not parse evaluation job ID from sbatch output: $evaluation_output" >&2
  exit 1
fi

printf 'OOD_PREFLIGHT_JOB=%s\nOOD_LOCKED_EVALUATION_JOB=%s\n' "$preflight_job" "$evaluation_job"
echo 'The locked job is submitted with afterok and cannot run unless preflight succeeds.'
echo "Preflight archive: results/ood-generalization-locked-preflight-${preflight_job}"
echo "Evaluation archive: results/ood-generalization-locked-${evaluation_job}"
