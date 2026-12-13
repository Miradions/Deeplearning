# Bounded carry-flatness shaping: declared experiment

## First preserve completed comparisons

`sbatch archive-comparisons.slurm` evaluates the final policies of all eight completed
entropy/precision branches on their saved validation poses, copies resolved configs,
metadata, summaries, progress and validation histories and SLURM output into a unique
`results/controlled-comparisons-TIMESTAMP` directory, records final artifact hashes,
and produces learning-curve PNG/SVG figures. Models remain on VSC. The exporter
checks all source summaries before starting. It does not modify source directories.

The repeated control results are deliberately preserved as eight experiment branches,
not counted as eight independent training seeds. Existing plotting keeps experiment
names distinct; returns from different reward functions should not be compared as
if they measured the same objective. These first eight branches use original reward.

## Hypothesis and one intervention

Hypothesis: optional within-stage flatness shaping may improve learned carry and
placement quality. Off-centre closing and tilt are associated with failure; neither
association proves the reward is the cause. No change to action mapping, physics,
detector, success thresholds, stage transitions or base stage scores is allowed.

For stacking only, multiply the existing lift and align shaping terms by:

`factor = 1 - w * (1 - exp(-(tilt_deg / 20)^2))`

Control weight `w=0`; trial `w=0.5`. The factor is smooth, equals one at zero tilt,
and lies between 0.5 and 1 in the trial. It never removes an entire stage's reward.
Stage 1 remains `2 + discounted_lift`, stage 2 `3 + discounted_align`; other
stages and success scores are untouched. Old configurations default to weight zero,
retaining original reward. Tilt uses the existing nearest-face measure, respecting
the cube's face symmetry. The 20-degree scale and .5 weight are predeclared choices,
not tuned against final-test performance. Log terms reflect the discounted shaping.

This does not reward centering directly and might fail to solve acquisition problems.
Check for avoiding lift, dropping tilted cubes or lingering in an earlier stage.
Do not loosen detector criteria in response to an unfavorable result.

## Paired design

Use the same best checkpoints previously audited, jobs 62733307 (source seed 0)
and 62733308 (source seed 2). For each source, independent continuation seeds
100 and 101 each produce a control and trial. Both branches in a pair inherit the
same weights/normalizer, use the same continuation seed and fresh optimizers.

| Array index | Source seed | Continuation seed | Weight |
|---|---:|---:|---:|
| 0 | 0 | 100 | 0 control |
| 1 | 0 | 100 | .5 trial |
| 2 | 0 | 101 | 0 control |
| 3 | 0 | 101 | .5 trial |
| 4 | 2 | 100 | 0 control |
| 5 | 2 | 100 | .5 trial |
| 6 | 2 | 101 | 0 control |
| 7 | 2 | 101 | .5 trial |

Each branch gets 1,024,000 additional transitions. All source PPO settings remain:
entropy .01, target KL .02, learning rate .0003, four workers, standard noise,
unchanged normalization, 1 cm max XYZ increments, easy start, 300-step horizon,
XY ±4 cm, zero yaw. The existing 50-pose validation set monitors progress and
selects optional best checkpoints. Primary outcome uses **final**, not best.
No normalization resets, noise clamps or larger worker counts are bundled.

These are four continuation pairs nested in two selected source policies, not four
independent complete curriculum seeds. Seed 1's earlier failure remains reportable.
No demonstration learning is used. No superiority is claimed before results.

## Separate final comparison

Predeclare a new 200-pose XY ±4 cm, zero-yaw set with generator seed 20261124,
named `flatness_final_200_v1`. Do not use it in training callbacks or checkpoint
selection. Generate/evaluate once all eight branches finish and lock the final
checkpoints. Evaluate baseline sources too, as reference, on the same new poses.
Compare final success with paired per-pose outcomes, broken down by source and
continuation. Include episode lengths, truncations and no-grasp/lift/tilt/offset/
release observations. Report uncertainty and limited independent source count.

Secondary, diagnostic only: existing validation learning curves, closing offsets,
tilt events and rotation-only set, especially 30–45 degrees. Once final results
influence a new design, that 200-pose set is no longer untouched for the next design;
reserve another final set if needed. Do not compare raw returns across reward branches.

## Launch and resources

Only after the archive job succeeds: `sbatch compare-flatness.slurm`.
Eight four-core jobs, at most four simultaneous (`--array=0-7%4`), with a two-hour
limit each. Total new budget is 8,192,000 transitions. Expect approximately two
waves of ordinary 1M-step jobs, subject to queue and runtime variation. These are
bounded jobs, not a claim of available credits. The script logs source hashes.

## Local validation completed

Reward tests check bounded smooth discount, original zero-weight behavior,
stage ordering, unchanged non-carry stages and rejection of invalid parameters.
Two scripted trajectories with and without shaping have identical observations,
stages and success. Environment geometry/detector/Gymnasium checks pass.
VSC policy performance remains untested until submitted jobs finish.
