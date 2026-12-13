# Movement-increment comparison after the closing-offset audit

The precision audit (job 62736305, completed 0:0 in 37 seconds) supports testing
movement precision, but does not establish a causal explanation for every failure.

Before the first measured closing-threshold crossing, median absolute world-Y
offsets were:

| Seed | Successful episodes | Failed episodes |
|---|---:|---:|
| 0 | 3.21 mm (33 episodes) | 12.61 mm (17 episodes) |
| 2 | 1.86 mm (46 episodes) | 10.18 mm (4 episodes) |

Y actions were saturated for roughly 95–100% of many approach/carry/placement
stage steps. These are step-weighted fractions; long stalled failures contribute
more rows. The first measured closing event is not necessarily pad contact, and
offsets can correlate with initial pose difficulty rather than cause the outcome.
Results reproduced the earlier checkpoint scores (33/50 and 46/50).

Submit once: `sbatch compare-precision.slurm`.

| Array index | Seed | Source best | Maximum XYZ target increment |
|---|---:|---|---:|
| 0 | 0 | 62733307 | 0.01 m control |
| 1 | 0 | 62733307 | 0.005 m trial |
| 2 | 2 | 62733308 | 0.01 m control |
| 3 | 2 | 62733308 | 0.005 m trial |

Both branches inherit the same source configuration, weights and normalizer per
seed and start fresh optimizers. Entropy remains 0.01, target KL 0.02, four workers,
learning rate 0.0003, budget 1,024,000 new interactions, 300-step episode limit,
XY variation ±4 cm, zero reset yaw, unchanged reward and easy ready pose. Only
`env.ee_delta_limit` differs among learning/task settings; names differ for tracking.
No normalization or action-noise reset is applied. Checkpoint hashes are logged.

The control repeats the entropy-comparison control protocol. We use a new paired
control so source selection, code state and records are explicit; no improvement
is assumed. These selected seeds do not replace a full protocol rerun including
the unsuccessful seed 1.

Primary comparison: final success on identical ±4 cm validation poses, paired by
pose. Secondary: duration/timeout, grasp, tilt/alignment failure patterns and final
rotation-set evaluation. Also evaluate each source checkpoint with the alternative
increment without training if separating immediate controller effects from learned
adaptation becomes necessary. Best scores are labeled secondary. A new untouched
test set is needed for final generalization claims.

The environment uses continuous actions: 1 cm is a maximum commanded target
increment, not a minimum physical hand-motion resolution. Halving it changes the
transition dynamics and inherited policy timing. The trial may help saturation but
slow completion or disrupt learned behavior. Keep the horizon/budget unchanged
for this experiment, and report resulting timeouts rather than silently extending it.
