# Paired entropy fine-tuning experiment

Submit once from the VSC project root: `sbatch compare-entropy.slurm`.

| Array index | Seed | Source job / checkpoint | Entropy |
|---|---|---|---:|
| 0 | 0 | 62733307 / best | 0.01 control |
| 1 | 0 | 62733307 / best | 0 trial |
| 2 | 2 | 62733308 / best | 0.01 control |
| 3 | 2 | 62733308 / best | 0 trial |

Both branches inherit the exact saved source configuration, model weights and
normalization pair, including per-dimension log standard deviations. They start
fresh optimizers. The budget is 1,024,000 new transitions per branch. Seed 2 uses
the latest KL-threshold best (92%), not the older 94% checkpoint.

Matched settings include four workers, learning rate 0.0003, target KL 0.02,
unchanged shaped reward, fixed easy ready pose, XY spawn half-ranges 0.04 m,
zero spawn yaw, observation normalization and the existing 50-pose 4 cm
validation set. Inherited noise is neither clamped nor reset. Normalization is
not reset. The same seed is used within each pair, although trajectories naturally
diverge after policy updates. Source/checkpoint/statistics/pose hashes appear in
the SLURM log. The trainer records resolved configuration and source run metadata.

Primary outcome: final deterministic stacking success on the same saved 50 poses,
paired by pose. Secondary outcomes: final grasp/stage metrics, action standard
deviations by dimension, validation trajectory and optimizer/KL behavior. Selected
best scores are secondary and labeled as such. Compare final checkpoints against
the new matched controls, not only against older runs. A fresh independently
defined test set is still required for final generalization claims.

Four jobs request four CPUs each, up to two hours each. The scheduler may run them
in parallel or queue some. These are four million new transitions in total,
not a guarantee of improvement. Only seeds 0 and 2 are included; this is a
diagnostic comparison conditional on selected source policies, not an unbiased
three-seed evaluation of the complete method.

Use `sacct -M wice -j JOB --format=JobID,State,Elapsed,ExitCode` and
`entropy-compare-JOB_INDEX.out/.err` to inspect the jobs. No source run is modified.
