# Yaw-failure diagnostic

This is an evaluation-only follow-up to journal entry J-013. It does not train,
select, or modify any policy. One invocation evaluates all twelve existing BC and
final-PPO checkpoints plus the scripted expert on one matched 100-pose set. The
preflight passed on VSC (job 62988744), and the paired pose set is locked. The
two-episode BC smoke passed on VSC (job 62989253), including JSON validation and the
expected pose-set hash. Diagnostic job 62999272 failed because `PPO.load` restores an
optimizer with two parameter groups into its one-group default. The later smoke job
63002611 failed because the inference helper passed unsupported `device` into
`ActorCriticPolicy.__init__`. Both are code failures, not experiment results.

The loader now follows the pinned SB3 2.4.1 API: resolve the device with `get_device`,
construct the policy without a `device` kwarg, move it with `.to(device)`, and strictly
restore only policy weights. A local isolated environment matching the project pins
passed all 41 project tests with zero skips. Tests created real SB3 BC-container and
`BCRegularizedPPO` two-optimizer-group archives, verified exact deterministic action/state
parity, and completed a one-context end-to-end diagnostic through all twelve policies,
the scripted expert, frozen normalization, JSON serialization, and final-summary
validation. This is engineering evidence only; it is not a stacking result and did not
load or modify the VSC checkpoints. No VSC job was submitted.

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

## Preflight SLURM job

From the VSC project root, first confirm the checkout is on the latest `improving`
branch and inspect `git status --short`; preserve any existing local changes. Then
submit the preflight job and capture its ID:

```bash
job_id=$(
  unset SLURM_GET_USER_ENV SLURM_EXPORT_ENV
  sbatch --parsable --export=ALL preflight-yaw-failure-diagnostic.slurm
)
job_id=${job_id%%;*}  # --parsable may return JOB_ID;CLUSTER
printf 'Preflight job: %s\n' "$job_id"
```

The job runs the real SB3 inference/archive tests, yaw-plan tests, the complete
miniature diagnostic integration (all policy labels and the scripted expert), the
diagnostic tests, and final-reporting tests. It fails if any test fails or is skipped.
It then resolves the twelve checkpoint directories from the tracked job logs, checks
checkpoint artifacts, generates the fixed-seed pose set only if it does not already
exist, and runs the full `preflight` command. An existing pose set is never replaced:
it is validated and either reused or causes the preflight to fail. The job neither
commits files nor submits the evaluation or starts training.

After module loading and virtual-environment activation, the launcher removes only
the module's stale `/PyYAML/6.0-GCCcore-12.3.0/` path and the activated venv's
`lib/python3.11/site-packages` entry from `PYTHONPATH`. It preserves unrelated module
paths, including SciPy and Protobuf, then adds the repository's `project-files`
directory at the front. Prioritizing the whole virtual environment on `PYTHONPATH`
would select an incompatible Protobuf. Before activation it clears inherited `PYTHONHOME` and
`PYTHONUSERBASE`, then runs `scripts/check_diagnostic_runtime.py` to fail fast unless
Python 3.11 and every directly used pinned dependency match `requirements-common.txt`.
The smoke and full-evaluation launchers perform the same version check.

It requests one CPU, 8 GB RAM and two hours. Output is written to
`yaw-failure-preflight-${job_id}.out` and `.err`; the final line is
`YAW_DIAGNOSTIC_PREFLIGHT=PASS` or `...=FAIL`. A nonzero job exit means do not submit
the evaluation:

```bash
sacct -j "$job_id" --format=JobID,State,ExitCode
grep 'YAW_DIAGNOSTIC_PREFLIGHT=' "yaw-failure-preflight-${job_id}.out"
```

After a PASS, inspect the output, the existing worktree status and pose-set hash:

```bash
cd "$VSC_DATA/deep_learning/project"
git status --short
sha256sum project-files/evaluation/stack_yaw_diagnostic_pairs_v1.json
git pull --ff-only origin improving
test "$(sha256sum project-files/evaluation/stack_yaw_diagnostic_pairs_v1.json | awk '{print $1}')" \
  = "9f8e80b9260f65ffd7c83626cf94e2bfb6cb34bcaec72fab364c8322ac9b35a3"
```

The pose JSON was committed separately as `64d34f4`; its byte-for-byte SHA-256 is
the value above. Preserve other local VSC changes and do not use `git clean`,
regenerate the pose set, or overwrite it.

The diagnostic evaluator also has a `smoke` mode. It loads real BC and PPO checkpoints
and their frozen normalizers, evaluates the first matched zero/random-yaw context for
each, verifies that the pose-set hash is exactly the previously locked
`9f8e80b9260f65ffd7c83626cf94e2bfb6cb34bcaec72fab364c8322ac9b35a3`, and writes
per-policy normalization metrics and a JSON summary. The PPO is essential: it exercises
loading a fine-tuned checkpoint whose optimizer state has multiple parameter groups.
To run it as a VSC batch job that validates both policies and all output files before
reporting success:

```bash
(
  unset SLURM_GET_USER_ENV SLURM_EXPORT_ENV
  sbatch --export=ALL smoke-yaw-failure-diagnostic.slurm
)
```

The job uses the yaw-trained seed-0 BC and PPO checkpoints and writes to a unique
`results/yaw-failure-diagnostic-smoke-${SLURM_JOB_ID}/` directory. Its final
`SMOKE_JSON=PASS` line is emitted only after the pose hash, both checkpoint artifacts,
four paired episode records, both normalizers and the JSON summary are validated. It
exits nonzero on any failure and never generates poses or changes checkpoints.

Alternatively, run the evaluator directly from a VSC project shell after the code
is updated and the preflight passes:

```bash
module load PyTorch-bundle/2.1.2-foss-2023a-CUDA-12.1.1
module load Mesa/23.1.4-GCCcore-12.3.0
unset PYTHONHOME PYTHONUSERBASE
source .venv-aloha/bin/activate
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD/project-files${PYTHONPATH:+:$PYTHONPATH}"
python project-files/scripts/check_diagnostic_runtime.py

eval_set=project-files/evaluation/stack_yaw_diagnostic_pairs_v1.json
expected_sha256=9f8e80b9260f65ffd7c83626cf94e2bfb6cb34bcaec72fab364c8322ac9b35a3
actual_sha256=$(sha256sum "$eval_set" | awk '{print $1}')
test "$actual_sha256" = "$expected_sha256"
smoke_out="results/yaw-failure-diagnostic-smoke-manual-$(date -u +%Y%m%dT%H%M%SZ)"
test ! -e "$smoke_out"
bc_run_dir=$(sed -n 's/^RUN_DIR=//p' stack-bc-62909315_0.out)
ppo_run_dir=$(sed -n 's/^RUN_DIR=//p' ppo-both-yaw-62909317_0.out)
test -n "$bc_run_dir" && test -n "$ppo_run_dir"
test -f "$bc_run_dir/final_model.zip" && test -f "$bc_run_dir/vecnormalize.pkl"
test -f "$ppo_run_dir/final_model.zip" && test -f "$ppo_run_dir/vecnormalize.pkl"

python project-files/scripts/yaw_failure_diagnostic.py smoke \
  --eval-set "$eval_set" \
  --expected-sha256 "$expected_sha256" \
  --output-dir "$smoke_out" \
  --run "yaw_bc_s0=$bc_run_dir" \
  --run "yaw_ppo_s0=$ppo_run_dir"
```

The smoke command refuses to overwrite its output directory or use a pose set with
any other hash. It runs only the first matched pair per checkpoint (four episodes)
and does not modify the pose set, checkpoints, or normalizers. For the SLURM route,
require its final `SMOKE_JSON=PASS` marker; for the direct route, require a zero exit
and `SMOKE_SUMMARY=... EPISODES=4` after the evaluator's internal output validation.
In either case, inspect both per-policy JSON files before the full diagnostic.

After smoke passes, manually submit the full diagnostic with:

```bash
(
  unset SLURM_GET_USER_ENV SLURM_EXPORT_ENV
  sbatch --export=ALL run-yaw-failure-diagnostic.slurm
)
```

If you capture a returned `--parsable` value for tracking, it can include a
cluster suffix such as `123456;wice`. Strip it before using the value as a job ID.

Smoke job 62989253 tested only BC and therefore did not exercise the optimizer-group
loading issue. Full diagnostic job 62999272 reached all three yaw BC checkpoints, then
failed on yaw PPO seed 0 with a parameter-group mismatch. The diagnostic and shared
evaluator now load only saved policy parameters; optimizer state is ignored. Smoke job
63002611 then exposed the invalid `device` policy-constructor kwarg, which is fixed by
using SB3's actual `get_device`/`Module.to` APIs. The isolated local run used Python
3.11.9, torch 2.1.2+cpu, NumPy 1.25.1, SB3 2.4.1, Gymnasium 1.0.0, MuJoCo 3.8.1 and
dm-control 1.0.41; `pip check` was clean. All 41 project tests passed with zero skips.
The real-archive tests confirmed one optimizer group for the BC fixture, two for the
PPO fixture, exact restored state/action parity, and strict rejection of a missing
policy weight. The miniature full evaluator wrote and validated all 13 per-policy
files and the final summary; the dual BC/PPO smoke wrote and validated four episodes.
These are local engineering fixtures only. Do not treat jobs 62999272 or 63002611 as
research evidence. Later preflight jobs 63002967 and 63003021 failed the runtime guard:
the module-provided PyYAML 6.0 path shadowed the venv's installed PyYAML 6.0.3. The
confirmed targeted fix filters that stale module path and the venv site-packages entry
while retaining unrelated module paths; the interactive VSC shell verified PyYAML
6.0.3, Protobuf 4.24.0, the runtime guard, and `pip check` after applying it. These
jobs did not produce policy results. The Flatpak/libmount warning also appeared in
63003021, but remains a separate, undiagnosed issue and was not the terminating error.

### SLURM user-environment retrieval holds

The reported `user env retrieval failed requeued held` message is not emitted by this
Python evaluator. The checkout contains the Python failure logs for job 62999272,
but no matching scheduler record, job stderr for the hold, or submit-shell environment
values. Job 63002611's reported constructor failure also has no local job log. Slurm
documents login environment reconstruction through
[`--get-user-env`](https://slurm.schedmd.com/sbatch.html#OPT_get-user-env).
One plausible trigger is an interactive session exporting `SLURM_GET_USER_ENV=1`
and/or `SLURM_EXPORT_ENV=NONE`; a later `sbatch` can inherit those variables and ask
the compute node to reconstruct a login environment. The diagnostic launchers now
explicitly request `--export=ALL`, but that alone does not establish whether either
variable was present in the user's submission shell. Submit from a clean subshell:

```bash
(
  unset SLURM_GET_USER_ENV SLURM_EXPORT_ENV
  sbatch --export=ALL smoke-yaw-failure-diagnostic.slurm
)
```

If the hold recurs, capture the submit-shell variable values and scheduler records
before resubmitting; do not repeatedly retry a held job:

```bash
printf 'SLURM_GET_USER_ENV=%s\nSLURM_EXPORT_ENV=%s\n' \
  "${SLURM_GET_USER_ENV-<unset>}" "${SLURM_EXPORT_ENV-<unset>}"
read -r -p 'Held job ID: ' held_job_id
scontrol show job -dd "$held_job_id"
sacct -j "$held_job_id" --format=JobID,JobName,State,ExitCode,Elapsed,NodeList
```

This symptom may also be cluster-side identity/LDAP or compute-node environment
retrieval failure. If the variables are unset and the reason persists, provide the
captured records to VSC support; a login-node shell-script edit cannot repair a
failure before the batch script starts.

That launcher rechecks the twelve `RUN_DIR`s and executes all policies in one job.
It writes `results/yaw-failure-diagnostic-${SLURM_JOB_ID}/` with 13 per-policy
episode JSONs and `summary.json`, plus SLURM stdout/stderr. Do not select or retrain
a checkpoint from this diagnostic; it is not a new untouched generalization test.

### Flatpak/libmount incompatibility

This is separate from both Python checkpoint-loading failures and the Slurm
environment-retrieval hold. The repository, pinned Python requirements, and three
diagnostic launchers contain no Flatpak or `libmount` invocation. The local audit host
is Windows, and no exact Flatpak command, stderr, VSC library versions, or linker
environment for the reported incompatibility is present in the checkout. Its root
cause therefore cannot be confirmed here; do not change MuJoCo, PyTorch, or Slurm
settings based on a guessed library conflict. To diagnose it independently, provide
the exact failing command and complete stderr, plus the Flatpak/libmount versions and
the relevant library search path from the host where it occurs.

## Batched regression tests

Use the isolated project environment matching the pins in `requirements-common.txt`,
then run the runtime guard, dependency-consistency check, and full test suite:

```bash
python project-files/scripts/check_diagnostic_runtime.py
python -m pip check
python -m unittest discover -s project-files/tests -v
```

Verified locally on Python 3.11.9 with torch 2.1.2+cpu, NumPy 1.25.1,
stable-baselines3 2.4.1, Gymnasium 1.0.0, MuJoCo 3.8.1 and dm-control 1.0.41:
`pip check` reported no broken requirements and the complete suite ran 41 tests with
41 passed, 0 failed and 0 skipped. The miniature end-to-end fixture uses actual SB3
archives generated without calling `PPO.learn`; it evaluates all twelve labels and
the expert on one matched context, then validates the per-policy JSONs and final
summary. A separate BC+PPO smoke validates four paired episodes. These outputs are
temporary test fixtures, not saved research results.
