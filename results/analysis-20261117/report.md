# Confirmed evidence: stacking interventions and CPU scaling

Consolidated 17 November 2026 from committed JSON/CSV artifacts. GPU results have not yet been supplied (last shown pending), and latest CPU continuation results are not included. This report loads no model and makes no new performance measurement.

The current evidence favors retaining the original reward, entropy coefficient 0.01 and 1 cm maximum movement increment as the baseline. Removing entropy and halving the increment lowered final success in both tested pairs. Bounded flatness shaping was mixed across four paired continuations; one strong branch is not evidence of a consistent method-level improvement.

## Final policy comparisons

| Experiment | Source | Continuation | Control | Trial | Change (pp) | Gained / lost poses |
|---|---:|---:|---:|---:|---:|---:|
| entropy | 0 | 0 | 36/50 (72%) | 24/50 (48%) | -24 | 0 / 12 |
| entropy | 2 | 2 | 46/50 (92%) | 40/50 (80%) | -12 | 1 / 7 |
| precision | 0 | 0 | 36/50 (72%) | 30/50 (60%) | -12 | 4 / 10 |
| precision | 2 | 2 | 46/50 (92%) | 31/50 (62%) | -30 | 1 / 16 |
| flatness | 0 | 100 | 116/200 (58%) | 114/200 (57%) | -1 | 18 / 20 |
| flatness | 0 | 101 | 122/200 (61%) | 122/200 (61%) | +0 | 24 / 24 |
| flatness | 2 | 100 | 174/200 (87%) | 169/200 (84.5%) | -2.5 | 19 / 24 |
| flatness | 2 | 101 | 171/200 (85.5%) | 187/200 (93.5%) | +8 | 22 / 6 |

The entropy and precision results use the **same 50 reused validation poses** and final checkpoints after 1,024,000 additional transitions per branch. The trials are entropy 0 versus 0.01 and 0.5 cm versus 1 cm maximum XYZ target increment. Each pair starts from matching selected best source weights/normalizer, uses matching seeds and fresh optimizers. These are selected source policies 0 and 2, not a full rerun of three independent curriculum seeds. Seed 1's previous stacking failure remains part of the study.

The flatness results use the **declared new 200-pose ±4 cm zero-yaw final comparison**, excluded from training callbacks and checkpoint selection. Four continuation pairs are nested within two selected source policies, with continuation seeds 100/101. The trial changes only bounded within-stage flatness credit (weight 0.5 versus zero). All final checkpoints receive the same evaluation poses in the same order. This set has now been examined and is no longer untouched for subsequent adaptive choices.

The source checkpoints scored 123/200 (61.5%) and 178/200 (89%) on that final set. Source 2's checkpoint here is the later 92%-validation KL-threshold source, not its older 94%-validation checkpoint.

"Gained / lost" counts are paired changes: trial succeeds where control fails / trial fails where control succeeds. They are descriptive, not a significance test. Equal success rates can conceal different solved poses. Do not pool all pose evaluations as independent training replications or infer a universal optimum from these selected runs. Successful-episode duration is conditional on success and can change because the successful subset changes.

![Paired final outcomes](paired_success_comparisons.png)

## Learning histories

![Validation learning curves](validation_learning_curves.png)

These individual curves retain negative outcomes and show only the additional run counter; prior curriculum interactions are not included on the x axis. Control outcomes for the entropy and precision runs reproduce the same per-pose success and return values (verified from saved final evaluations). They are preserved as separately executed artifacts, **not counted as additional independent sources**. There is no across-seed confidence band. Fluctuation and best-checkpoint selection must not be confused with systematic improvement. Final scores, not maxima, are used above.

Flatness training histories/configurations have not yet been copied into the local result package available to this report. Its final evaluations and per-pose outcomes are present; no missing learning curves have been reconstructed or invented. Raw returns should not be compared directly across reward designs.

## HPC measurements

| Workload | Workers | Mean transitions/s | Timing repeats |
|---|---:|---:|---:|
| simulation | 1 | 1,545.8 | 3 |
| simulation | 4 | 4,839.9 | 3 |
| simulation | 16 | 10,124.6 | 3 |
| ppo | 4 | 1,903.8 | 3 |
| ppo | 16 | 3,897.0 | 3 |

Simulation-only speedup: 4 versus 1 workers **3.13×**; 16 versus 1 **6.55×**. Complete timed PPO: 16 versus 4 **2.05×**. The independent benchmark jobs ran on `l33c32n3` and `l33c27n4`, so cross-panel throughput is not a paired same-host comparison.

![CPU scaling](hpc_scaling.png)

Simulation-only measurements use pregenerated random actions, no policy inference/rendering, a warm-up and 1,000 timed steps per worker; worker startup is separate. One worker uses DummyVecEnv and multiple workers use spawned SubprocVecEnv. Full PPO measures inference/collection, normalization, IPC, GAE and optimization, but excludes setup, validation, checkpoint writes and rendering from learning throughput. Each run has 65,536 transitions, aggregate rollout 2,048, batch 256, ten epochs, one Torch thread and target-KL stopping disabled for a fixed optimization workload. Four workers use 512 steps each, sixteen use 128: the GAE/trajectory boundaries change, so speed does not establish equal learning quality.

Collection falls from about 27.4 seconds to 9.8 seconds per PPO run; optimization remains about 7.0 seconds. Sixteen workers therefore accelerate collection, not the unchanged optimizer workload. Both measurements reserve a 16-core allocation even during smaller-worker cases. No direct four-core billing comparison or actual credit total is established. Timing points are three repeats, not independent training seeds. Metadata includes dirty Git states and package versions; a source commit alone does not fully reconstruct every uncommitted file at execution time.

CPU-versus-GPU performance remains **unmeasured in these saved inputs**. No GPU benefit, GPU disadvantage, or hardware optimum is claimed.

## What follows from this evidence

1. Preserve the original baseline and all negative/mixed branches; report the failed original seed as well as successful selected policies.
2. Review the currently submitted ±4 cm continuations against their actual sources and complete learning histories before another method change.
3. Separate the GPU/runtime decision from the learning-method decision. More throughput is not a solution to grasp alignment, tipping or recovery.
4. Freeze a complete stage/selection/budget protocol before an all-seed rerun; count ancestor interactions and record lineage.
5. If training plateaus, expert imitation followed by PPO can be evaluated as a **separate method**, not presented as pure PPO or assumed to generalize automatically.
6. Sparse-versus-shaped and direct-versus-curriculum equal-budget comparisons remain pending; these ablations do not replace them. Reserve a new untouched test only after locking a future protocol.

## Package provenance

- Entropy/precision archive: `results/controlled-comparisons-20261117T172139354359Z/`.
- Flatness final outcomes: `results/flatness-final-62737746/`.
- HPC: `results/hpc/wice-62738229.json`, `results/hpc/ppo-runtime-62738393.json`.
- `provenance.json` records exact input hashes; `paired_comparisons.csv` preserves all eight pair outcomes and discordance counts; `hpc_summary.csv` records descriptive timing summaries.
- PNG and SVG are provided for each figure; SVG text is editable. Figures contain descriptive estimates only and no unsupported significance annotations.
