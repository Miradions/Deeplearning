# Yaw-failure diagnostic

This is an evaluation-only follow-up to journal entry J-013. It does not train,
select, or modify any policy. One invocation evaluates all twelve existing BC and
final-PPO checkpoints plus the scripted expert on one matched 100-pose set. The
tooling is implemented; the paired set has not been generated and no evaluation
or VSC job has been run.

## Design

- The independent variable is movable-cube yaw: each of 50 fresh position/target
  contexts is evaluated once at zero yaw and once at a uniformly sampled yaw in
  `[-45°, +45°]`. Both arms share the same position, target, episode reset seed,
  environment settings, and locked pose-set file.
- Position ranges match `bc_stack_both_yaw.yaml`: movable cube X ±5 cm / Y ±10 cm,
  target X ±4 cm / Y ±10 cm around their configured nominal positions, and at
  least 10 cm cube-centre separation. Random yaw is sampled independently of the
  50 contexts from a uniform distribution over ±π/4; only movable-cube yaw changes
  within a pair.
- Checkpoint groups are yaw/zero-yaw training × BC/final PPO × seeds 0/1/2.
  Evaluation uses deterministic actor means and each checkpoint's frozen normalizer.
- Pose generation uses reserved independent seeds 20261208 (position/target contexts)
  and 20261209 (yaw draws). The evaluator refuses a pose set with different seeds,
  context pairing, ranges, or minimum separation.
- Per-episode output includes maximum stage, timeout, final support/release/gripper/
  contact/position/tilt/speed predicates, the consecutive stable-step count, and
  normalized quaternion clipping. Summary output includes Wilson intervals, paired
  exact McNemar tests, the per-checkpoint zero-vs-random yaw comparison, and
  phase-conditioned nearest-neighbor expert-action disagreement.
- Maximum budget is 1,300 episodes (12 checkpoints × 100 starts plus 100 expert
  starts), at most 390,000 environment steps, one CPU task, 8 GB RAM and a four-hour
  wall-time cap. This is a conservative estimate based on prior final-evaluation
  allocations; no training interactions or GPU requirements.

## Predeclared hypotheses and interpretation

These criteria were recorded in J-013 before this evaluation. Treat this as a
mechanism diagnostic, not a new generalization test, checkpoint-selection set, or
causal experiment.

1. **PPO fine-tuning degradation:** within each yaw-trained seed, compare its BC
   checkpoint with its final PPO checkpoint on the same 50 random-yaw poses. Support
   this hypothesis only if BC exceeds PPO by at least 20 percentage points and exact
   paired McNemar `p < 0.05` for at least two of three seeds.
2. **Expert/physical yaw difficulty:** compare scripted-expert success on paired
   random-yaw and zero-yaw contexts. Flag a drop only if random yaw is at least 10
   percentage points worse and exact McNemar `p < 0.05`; inspect the terminal
   predicates and require a consistent yaw-linked failure predicate before treating
   this as evidence for one physical mechanism.
3. **Quaternion normalization/clipping:** for yaw-trained PPO on random-yaw poses,
   flag normalization as a concern only when mean per-episode quaternion clipping
   among failures exceeds 5% and the rate of any clipping in failed episodes is at
   least twice the rate in successful episodes. If either outcome group is empty,
   classify this comparison as not evaluable. This is association, not causation.
4. **Hidden-phase/action ambiguity:** flag screening evidence only if the
   cross-phase/same-phase nearest-neighbor expert-action RMS ratio exceeds 2 for yaw
   demonstrations and the yaw excess `(cross-phase RMS - same-phase RMS)` exceeds
   twice the corresponding nonnegative zero-yaw excess. The subsampled neighbor
   analysis is descriptive and cannot prove that ambiguity caused PPO failure.

Always report per-seed results, paired discordances, 95% Wilson intervals and terminal
failure predicates. Failure to cross a threshold is inconclusive, not proof that a
mechanism is absent. Do not select or retrain a checkpoint from this diagnostic.

## Inputs and pre-submission gate

The committed job map is `both-yaw-comparison-jobs.txt`: yaw BC 62909315, zero-yaw
BC 62909316, yaw PPO 62909317, zero-yaw PPO 62909318. The twelve tracked stdout logs
contain `RUN_DIR=` entries. The local checkout confirms those entries, but it does
not mount the VSC run directories. **Current remote availability is therefore not
verified until the VSC preflight below passes.**

`preflight` resolves every checkpoint label and checks its model/config/metadata/
normalizer files, run method and seed, saved environment and normalization configs,
PPO-to-BC source lineage, demonstration dataset paths and hashes, the pose-set
contents, and the loadability/shape/settings of all twelve saved normalizers. It
loads no policy, runs no episodes and starts no training. The diagnostic evaluator
also checks that normalization is observation-only, `VecNormalize.training` is
false, and every run uses the same configured success thresholds.

## Complete VSC sequence

Run this from a clean VSC checkout. It deliberately stops on local changes instead
of overwriting them. Review the preflight report; `sbatch` is the final command and
is run by the user, not by this preparation task.

```bash
set -euo pipefail
cd "$VSC_DATA/deep_learning/project"

if [[ -n "$(git status --porcelain)" ]]; then
  echo "Stop: preserve or resolve existing VSC worktree changes before continuing." >&2
  git status --short
  exit 1
fi
git fetch origin
git switch improving
git pull --ff-only origin improving
test "$(git rev-parse HEAD)" = "$(git rev-parse origin/improving)"

module load PyTorch-bundle/2.1.2-foss-2023a-CUDA-12.1.1
module load Mesa/23.1.4-GCCcore-12.3.0
source .venv-aloha/bin/activate
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
test "$(python -c 'import stable_baselines3; print(stable_baselines3.__version__)')" = "2.4.1"
PYTHONPATH=project-files python -c 'from agents.common import StackingEnv; print("MuJoCo runtime import OK")'

# Run exactly the four integration tests that were skipped on Windows.
cd project-files/tests
python -m unittest -v \
  test_yaw_failure_diagnostic.YawFailureDiagnosticTests.test_paired_pose_set_is_repeatable_and_keeps_contexts_matched \
  test_yaw_failure_diagnostic.YawFailureDiagnosticTests.test_pose_validator_rejects_mismatched_target_and_reused_seeds \
  test_yaw_failure_diagnostic.YawFailureDiagnosticTests.test_terminal_success_predicates_separate_release_contact_and_motion \
  test_yaw_failure_diagnostic.YawFailureDiagnosticTests.test_environment_status_exposes_terminal_predicates
cd ../..

# Confirm the registry before consuming the two reserved seeds.
grep -nE '20261207|20261208|20261209|Next free seed' AGENTS.md

run_from_log() {
  local log="$1"
  local -a matches=()
  [[ -s "$log" ]] || { echo "Missing run log: $log" >&2; return 1; }
  mapfile -t matches < <(sed -n 's/^RUN_DIR=//p' "$log")
  [[ ${#matches[@]} -eq 1 && -n "${matches[0]}" ]] || {
    echo "Expected exactly one RUN_DIR in $log" >&2; return 1;
  }
  [[ -d "${matches[0]}" ]] || {
    echo "Saved run directory unavailable: ${matches[0]}" >&2; return 1;
  }
  printf '%s\n' "${matches[0]}"
}

runs=()
for seed in 0 1 2; do
  log="stack-bc-62909315_${seed}.out"
  run="$(run_from_log "$log")"
  runs+=("yaw_bc_s${seed}=$run")
done
for seed in 0 1 2; do
  log="stack-bc-62909316_${seed}.out"
  run="$(run_from_log "$log")"
  runs+=("zero_bc_s${seed}=$run")
done
for seed in 0 1 2; do
  log="ppo-both-yaw-62909317_${seed}.out"
  run="$(run_from_log "$log")"
  runs+=("yaw_ppo_s${seed}=$run")
done
for seed in 0 1 2; do
  log="ppo-both-yaw-62909318_${seed}.out"
  run="$(run_from_log "$log")"
  runs+=("zero_ppo_s${seed}=$run")
done

eval_set=project-files/evaluation/stack_yaw_diagnostic_pairs_v1.json
if [[ -e "$eval_set" ]]; then
  echo "Stop: refusing to replace an existing diagnostic pose set: $eval_set" >&2
  exit 1
fi
python project-files/scripts/yaw_failure_diagnostic.py prepare \
  --config project-files/configs/bc_stack_both_yaw.yaml --output "$eval_set"
python project-files/scripts/yaw_failure_diagnostic.py preflight \
  --eval-set "$eval_set" "${runs[@]}"
sha256sum "$eval_set"

# Inspect the preflight output above. Only an explicit terminal confirmation continues.
read -r -p "If the tests and preflight are clean, type SUBMIT to continue: " confirmation </dev/tty
[[ "$confirmation" == "SUBMIT" ]] || { echo "Stopped before commit/submission."; exit 1; }

# Lock and publish the exact pose set before evaluation.
git add -- "$eval_set"
git commit -m "Add paired pose set for yaw failure diagnostic"
git push origin improving
test -z "$(git status --porcelain)"

# User submission step; this does not train or modify any checkpoint.
sbatch run-yaw-failure-diagnostic.slurm
```

If the test invocation reports any of the four cases as skipped, stop; do not submit.
If `preflight` fails, repair only the missing/mismatched input provenance and rerun
preflight; do not regenerate the fixed-seed pose set under the same name.

## Prepare and lock the paired set

Run on the project environment after pulling `improving`, passing the four-test and
preflight gates above:

```bash
python project-files/scripts/yaw_failure_diagnostic.py prepare \
  --config project-files/configs/bc_stack_both_yaw.yaml \
  --output project-files/evaluation/stack_yaw_diagnostic_pairs_v1.json
```

The command refuses to overwrite an existing set. Review and commit the generated
JSON before evaluation; do not generate or evaluate a replacement under the same name.

## Batch-evaluate all saved checkpoints

The SLURM launcher `run-yaw-failure-diagnostic.slurm` resolves the twelve fixed
`RUN_DIR=` logs, rechecks required checkpoint files, loads the prescribed VSC
environment and runs one batched evaluation. Submit it only after the pose set is
committed and the VSC preflight succeeds.

From the repository root, collect each checkpoint directory from the corresponding
`RUN_DIR=` line. Run one command with exactly these twelve unique labels; replace each
`RUN_DIR_FROM_LOG` with its matching saved run directory:

```bash
python project-files/scripts/yaw_failure_diagnostic.py evaluate \
  --eval-set project-files/evaluation/stack_yaw_diagnostic_pairs_v1.json \
  --output-dir results/yaw-failure-diagnostic \
  yaw_bc_s0=RUN_DIR_FROM_LOG \
  yaw_bc_s1=RUN_DIR_FROM_LOG \
  yaw_bc_s2=RUN_DIR_FROM_LOG \
  zero_bc_s0=RUN_DIR_FROM_LOG \
  zero_bc_s1=RUN_DIR_FROM_LOG \
  zero_bc_s2=RUN_DIR_FROM_LOG \
  yaw_ppo_s0=RUN_DIR_FROM_LOG \
  yaw_ppo_s1=RUN_DIR_FROM_LOG \
  yaw_ppo_s2=RUN_DIR_FROM_LOG \
  zero_ppo_s0=RUN_DIR_FROM_LOG \
  zero_ppo_s1=RUN_DIR_FROM_LOG \
  zero_ppo_s2=RUN_DIR_FROM_LOG
```

The evaluator creates per-policy JSONs and one `summary.json`; it refuses an existing
output directory. Python does not submit a job; the copy-paste sequence's final,
user-run `sbatch` command submits the prepared evaluation. This diagnostic is not a
new untouched generalization test and should not be used for checkpoint selection.

## Batched regression tests

Run the complete project test suite in one test-runner invocation, including the
diagnostic, existing yaw-plan/reporting tests, and the simulator integration checks:

```bash
python -m unittest discover -s project-files/tests
```

The new diagnostic tests cover paired pose generation/validation, all-checkpoint
input validation, normalization/clipping reporting, phase-action disagreement,
terminal predicates, and paired statistics.
