# PPO fine-tuning behavior-retention diagnostic

## Question

Does the current exponential decay of the demonstration loss allow PPO to forget useful demonstrated actions, and does keeping the loss active retain task success?

The preceding yaw comparison does not establish the cause of failure. Its PPO logs show demonstration-action MSE increasing from about 0.0042 to 0.008 within roughly the first 20 actor updates, and later reaching about 2.7 as the imitation coefficient decays toward zero. This is evidence of drift on demonstration observations, not proof that decay caused task failure.

## Predeclared comparison

Use the completed zero-yaw BC array job `62909316` and its three saved BC checkpoints. Compare:

- **Control:** existing zero-yaw PPO-from-BC job `62909318`, with `bc_coef=1.0`, `bc_decay=0.99`.
- **Intervention:** a fresh PPO-from-BC run from the exact same per-seed BC checkpoints, with `bc_coef=1.0`, `bc_decay=1.0`.

Keep the both-cube position randomization, zero movable yaw, reward, PPO settings, 100 critic-only rollouts, 100-rollout actor LR ramp, initialization std 0.3, 5,120,000 interactions, BC data, and seed numbers fixed. The only training change is the imitation-loss decay factor. Do not change reward, actor learning rate, noise schedule, or observation normalization.

Prepare a fresh zero-yaw position-randomized diagnostic test set, with the same ranges as training:

| Role | Seed | Poses |
|---|---:|---:|
| Locked diagnostic test | 20261207 | 200 |

Generate the test set on VSC after pulling `improving`:

```bash
bash prepare-ppo-retention-eval-sets.sh
```

The script uses the repository pose generator with movable X/Y half-ranges 5/10 cm, target X/Y half-ranges 4/10 cm, zero movable yaw, and minimum cube separation 10 cm. Validate with `python project-files/scripts/validate_ppo_retention_eval.py`; commit and push the JSON file before training. Both arms continue to log the same source BC development set; that curve is secondary because it contains randomized yaw.

Run the fresh intervention after the datasets are committed:

```bash
bash run-ppo-bc-retention-diagnostic.sh
```

It submits the persistent-loss PPO array using the existing BC artifacts, then a paired final-checkpoint evaluation of all six baseline/intervention models on the same 200-pose diagnostic test. The baseline models are the existing final checkpoints from job `62909318`. Preserve the run logs and evaluation JSONs.

## Measurements and decision rule

Report for each seed and arm:

- deterministic final success on the shared 200 poses, Wilson 95% intervals, and exact paired McNemar results;
- `train/bc_mse` at each rollout, especially at the beginning, end of the actor LR ramp, and final rollout; use the mean of the final 10 rollouts for the endpoint comparison to smooth minibatch noise;
- coefficient value, explained variance, actor LR scale, standard deviation, reward-term/stage occupancy, and the complete development curve from the training logs.

Call the persistent-loss intervention evidence that decay contributed to retention failure only if:

1. its mean demonstration-action MSE across the final 10 rollouts is at least 50% lower than control for at least two of three matched seeds; and
2. all three seed-paired final-test differences favor persistent loss, with pooled exact McNemar p < 0.05.

If the action MSE criterion passes but the success criterion fails, conclude that PPO retained teacher actions better without improving stacking. If the action MSE criterion fails, the constant loss did not retain the teacher behavior as intended. If only task success changes without lower action MSE, do not attribute that change to behavior retention.

This is a diagnostic comparison, not a claim that the task is solved. A negative result leaves other causes open, including exploration noise, critic/advantage quality, and mismatch between demonstration and on-policy state distributions. Do not expand randomization until this comparison is recorded.
