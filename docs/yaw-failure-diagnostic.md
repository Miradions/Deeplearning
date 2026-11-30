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

## Preflight SLURM job

From the VSC project root, first confirm the checkout is on the latest `improving`
branch and inspect `git status --short`; preserve any existing local changes. Then
submit the preflight job and capture its ID:

```bash
job_id=$(sbatch --parsable preflight-yaw-failure-diagnostic.slurm)
printf 'Preflight job: %s\n' "$job_id"
```

The job runs the yaw-plan, yaw-diagnostic and final-reporting test modules; it fails
if any test fails or is skipped, including the four simulator-dependent tests. It
then resolves the twelve checkpoint directories from the tracked job logs, checks
checkpoint artifacts, generates the fixed-seed pose set only if it does not already
exist, and runs the full `preflight` command. An existing pose set is never replaced:
it is validated and either reused or causes the preflight to fail. The job neither
commits files nor submits the evaluation or starts training.

The launcher adds the repository's `project-files` directory to the front of
`PYTHONPATH` while preserving module-provided paths already in that variable. This
is required because the VSC environment supplies dependencies (including SciPy)
through the loaded modules.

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
git status --short
sha256sum project-files/evaluation/stack_yaw_diagnostic_pairs_v1.json
```

If the pose set was newly generated, manually review, commit and push that exact
file before evaluation; no launcher does this automatically:

```bash
git add -- project-files/evaluation/stack_yaw_diagnostic_pairs_v1.json
git commit -m "Add paired pose set for yaw failure diagnostic"
git push origin improving
```

Then submit the actual evaluation separately:

```bash
sbatch run-yaw-failure-diagnostic.slurm
```

That launcher rechecks the twelve `RUN_DIR`s and executes all policies in one job.
It writes `results/yaw-failure-diagnostic-${SLURM_JOB_ID}/` with 13 per-policy
episode JSONs and `summary.json`, plus SLURM stdout/stderr. Do not select or retrain
a checkpoint from this diagnostic; it is not a new untouched generalization test.

## Batched regression tests

Run the complete project test suite in one test-runner invocation, including the
diagnostic, existing yaw-plan/reporting tests, and the simulator integration checks:

```bash
python -m unittest discover -s project-files/tests
```

The new diagnostic tests cover paired pose generation/validation, all-checkpoint
input validation, normalization/clipping reporting, phase-action disagreement,
terminal predicates, and paired statistics.
