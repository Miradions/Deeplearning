# Checkpoint audit before further training

Submit `sbatch audit-policies.slurm` from the VSC project root after pulling `improving`.
The launcher has no array and requests one CPU for serial, non-rendering diagnostics.
Default sources are the best matching model/normalizer pairs from KL-threshold runs
62733307 (seed 0) and 62733308 (seed 2). Override with `JOB:SEED` arguments if needed.
Seed 2's older 94% checkpoint is a different policy; defaults audit the latest 92%
selected policy, not that older one.

Each audit creates a unique `policy-audit-TIMESTAMP` directory inside its source run:

- `report.json`: per-action standard deviations; all observation means/stds;
  normalization count; initial quaternion pre-clipping magnitudes and clipping
  fractions; paired episode outcomes and complete trace-episode summaries.
- `traces.csv`: every step of every saved validation pose, using the same best
  checkpoint: actions, contact flags, opening, cube height, tilt, XY/Z errors,
  linear/angular speeds, release, stability and success.

The rotation set is evaluated normally and with identity quaternion substituted
in the policy observation. A paired unrotated control uses exactly the same XYZ
poses/order with identity physical reset quaternions; both normal/masked variants
are also evaluated. Physics never receives the masked quaternion. The masking
applies throughout each episode, including carry, so it also hides tilt information.
It is a diagnostic ablation, not a deployable fix or a guaranteed isolated measure
of one causal mechanism. Initial-only clipping statistics do not characterize an
entire trajectory. The `--limit` option is only for engineering smoke checks.

The normalizer is frozen; the audit asserts mean, variance and count did not change.
Model, normalizer, config and pose-set SHA-256 hashes are saved. No model, pose file,
training code or source statistics are modified. Output directories cannot overwrite
an existing directory. Environment reset seeds are fixed for explicit trace/control
initialization; deterministic pose evaluation reuses the existing evaluator.

Event flags overlap. A cube losing grasp after lift may be a drop or intentional
release; the flag alone does not establish a failure cause. An open-but-touching
event can be a transient on a successful placement. Inspect failed trajectories,
final conditions and durations together. Keep detector thresholds unchanged.

After collecting results, choose one targeted intervention and predeclare its
checkpoint, budget, evaluation sets and comparison. Statistics capping, entropy
changes, noise clamping and increased worker count are not automatic fixes.

Local validation: exercised all four masking/control conditions and trace export on
two smoke poses; no normalization mutation; source model is an engineering smoke
checkpoint, so its performance is not research evidence. No VSC results from this
audit are claimed until the user supplies completed job artifacts.
