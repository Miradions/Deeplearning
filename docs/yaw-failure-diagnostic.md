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
  starts), at most 390,000 environment steps, one CPU task, and four hours. There are
  no training interactions or GPU requirements.

## Prepare and lock the paired set

Run on the project environment after pulling `improving`:

```bash
python project-files/scripts/yaw_failure_diagnostic.py prepare \
  --config project-files/configs/bc_stack_both_yaw.yaml \
  --output project-files/evaluation/stack_yaw_diagnostic_pairs_v1.json
```

The command refuses to overwrite an existing set. Review and commit the generated
JSON before evaluation; do not generate or evaluate a replacement under the same name.

## Batch-evaluate all saved checkpoints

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
output directory. No VSC job is submitted by this workflow. This diagnostic is not a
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
