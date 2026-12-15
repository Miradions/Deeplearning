#!/bin/bash
# Continue seed 2, then compare it with its preserved baseline on a fresh locked test.
# Generate and commit the required test set before running this script.
set -euo pipefail
cd "$(dirname "$0")"
test -n "${VSC_DATA:-}"
test -f .venv-aloha/bin/activate
eval_set=project-files/evaluation/stack_test_both_vsc39425_continue_s2_v1.json
test -f "$eval_set"
expected_eval_sha=f97915327a86b303ea3418350f43620518618d0219d17ab0e70903c461655c8a
actual_eval_sha=$(sha256sum "$eval_set" | cut -d' ' -f1)
test "$actual_eval_sha" = "$expected_eval_sha"
test -f ppo-gradual-62884078_2.out
test ! -e both-vsc39425-seed2-continuation-jobs.txt

source_run=$(sed -n 's/^RUN_DIR=//p' ppo-gradual-62884078_2.out | head -n 1)
test -n "$source_run"
for artifact in final_model.zip vecnormalize.pkl config.yaml eval_set.json eval_log.csv metadata.json summary.json; do
    test -f "$source_run/$artifact"
done

jobid() { cut -d';' -f1; }
continued=$(sbatch --parsable --array=2 continue-vsc39425-seed2.slurm 62884078 2048000 | jobid)
test -n "$continued"
evaluation=$(sbatch --parsable --dependency=afterok:"$continued" \
    evaluate-vsc39425-seed2-continuation.slurm "$continued" | jobid)
test -n "$evaluation"

echo "SEED2_CONTINUATION SOURCE=62884078 CONTINUED=$continued TEST=$evaluation"
echo "$(date -Iseconds) SEED2_CONTINUATION SOURCE=62884078 CONTINUED=$continued TEST=$evaluation" \
    >> both-vsc39425-seed2-continuation-jobs.txt
