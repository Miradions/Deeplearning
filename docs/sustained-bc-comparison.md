# Sustained imitation supervision during PPO

## Evidence motivating the question

The completed yaw-failure diagnostic is archived in `results/yaw-failure-diagnostic-63003283/`
(VSC job 63003283; commit 5153680). Its `.out` file reports the locked diagnostic-set hash,
all 13 policy evaluations, and `YAW_DIAGNOSTIC=PASS`; `.err` contains a separate
Flatpak/libmount warning. The confirmed run completed 1,300 episodes. Independent local
archive checks parse all 14 JSON files, confirm 100 episodes per policy, 50 matched contexts
per yaw condition, the same context positions/targets across all 13 outputs, the final
checkpoint label, and the locked SHA-256.

| Policy family | Random yaw, seed 0/1/2 | Zero yaw, seed 0/1/2 |
|---|---:|---:|
| Yaw BC | 30/50, 11/50, 26/50 | 24/50, 8/50, 32/50 |
| Yaw PPO | 0/50, 0/50, 0/50 | 0/50, 0/50, 0/50 |
| Zero-yaw PPO | 10/50, 22/50, 8/50 | 49/50, 50/50, 48/50 |
| Scripted expert | 50/50 | 48/50 |

The diagnostic's PPO-degradation rule is supported in all three seeds: yaw BC exceeds its
matched yaw PPO by 60, 22, and 52 percentage points on random yaw, with exact paired
McNemar p-values `1.86e-9`, `0.000977`, and `2.98e-8`. The physical-yaw-difficulty rule is
not supported: the expert succeeds on 50/50 random-yaw and 48/50 zero-yaw contexts; the
paired exact p-value is 0.5. Quaternion clipping is not evaluable under the declared rule
because all 150 random-yaw yaw-PPO episodes fail (there are no successes to compare).
The action-ambiguity screen is not supported: the yaw cross/same-phase action-RMS ratio is
8.84, but its cross-phase excess is 0.427 versus 0.473 for zero yaw, below the required
twofold excess criterion. These conclusions follow the thresholds in
[`yaw-failure-diagnostic.md`](./yaw-failure-diagnostic.md) and the implementation in
`yaw_failure_diagnostic.py`.

Terminal predicates narrow the failure mode. Across the 150 random-yaw yaw-PPO episodes,
112 reached stage 3 at least once, but none succeeded; 149 timed out. At timeout, 149 had
not released the cube, 141 still had robot contact, and 76 had the gripper below the
open-threshold predicate. The 112 stage-3-reaching episodes therefore generally carried
the cube to the target region without completing release and stable support. This is
consistent with the existing grasp/lift/hold failure pattern; it does not identify a
single causal component.

## What the existing curves say

All six PPO comparison runs used `train-ppo-both-yaw.slurm`: yaw BC sources from job
62909315 and zero-yaw sources from job 62909316, 5,120,000 steps per seed, 100 critic-only
rollouts, then a 100-rollout actor learning-rate ramp, `bc_coef=1.0`, `bc_decay=0.99`, and
BC minibatch 256. The yaw and control configs are
[`bc_stack_both_yaw.yaml`](../project-files/configs/bc_stack_both_yaw.yaml) and
[`bc_stack_both_equal_budget.yaml`](../project-files/configs/bc_stack_both_equal_budget.yaml);
they share the same position randomization, shaped reward, `carry_flatness_weight: 0`, PPO
parameters, normalization, seeds, and budget. Their declared differences are config name,
zero versus +/-45-degree movable yaw, and monitoring-set path. Demonstrations and BC
settings are fixed by jobs 62909313/14 and `train-bc-wide.slurm` (600 episodes collected,
failed demonstrations excluded from fitting, 40 epochs, batch 256, Adam 1e-3).

The tracked logs each contain 103 held-out evaluation records. At 198,656 steps, immediately
before the 100-rollout (204,800-step) critic warm-up ends, actor LR scale remains 0. By
249,856 steps, all six runs report 0% on that development evaluation: actor LR scale is
0.22 and the decayed BC coefficient is still 0.81. Explained variance at those six records
ranges from 0.457 to 0.921. Thus the collapse begins during the early actor hand-over,
before the imitation coefficient has materially decayed and without the very low explained
variance reported in some earlier runs. A decay-only experiment cannot directly explain or
prevent this first observed collapse; its narrower test is whether keeping supervision at
1.0 over the remaining training improves later recovery or final retention. By about
1.05M steps, the existing coefficient has fallen to 0.016; by 2.05M it is 0.000119; at
5.12M it is about `3.38e-11`. The zero-yaw PPO controls recover on their old development
set late in training; the yaw-trained PPOs do not show comparable recovery. Explained
variance is a critic-fit diagnostic, not proof of good policy behavior.

This timing is a material limitation of the proposed intervention. The chosen treatment
changes only `bc_decay` from 0.99 to 1.0 and should be interpreted as a test of sustained
supervision over the long tail, not as a test of the early LR hand-over itself. If the
treatment still collapses by the first post-warm-up evaluation, that is a negative result
for this decay-only hypothesis; do not respond by changing the LR ramp, reward, critic, or
normalizer in the same experiment.

## Preregistered single-factor comparison

- **Question:** Does retaining the BC loss at coefficient 1.0 throughout PPO improve
  final random-yaw stacking versus the existing 0.99-per-rollout decay schedule?
- **Treatment:** train three new yaw PPO runs from the exact yaw BC checkpoints in
  `stack-bc-62909315_0.out` through `_2.out`, with the same seeds 0/1/2 and all settings
  from job 62909317. Change only `--bc-decay 0.99` to `--bc-decay 1.0`.
- **Held fixed:** source BC model, dataset and episode split; observation normalizer; reward
  and environment; seed; PPO config and optimizer; initial std 0.3; 100 critic-only
  rollouts; 100-rollout actor LR ramp; `bc_coef=1.0`; batch size 256; and 5,120,000 total
  environment steps (including warm-up). The run code continues to assert exact initial
  BC evaluation reproduction and frozen normalization.
- **Comparator:** the preserved final yaw PPO checkpoints from job 62909317, one matched
  to each seed. Do not retrain, overwrite, or alter any source checkpoint.
- **Fresh evaluation sets:** development seed 20261210 (50 poses) and locked test seed
  20261211 (200 poses), both with movable X +/-5 cm/Y +/-10 cm, target X +/-4 cm/Y +/-10 cm,
  +/-45-degree movable yaw, and at least 10 cm cube separation. They are disjoint from
  one another. The test is used once for the six final checkpoints; it is not the previous
  yaw diagnostic set.
- **Primary decision:** call the treatment supported only if (a) at least two of three
  treatment seeds reach >=80% success on the fresh 200-pose test; (b) at least two matched
  seed comparisons improve by >=20 percentage points with exact paired McNemar p<0.05; and
  (c) no seed's paired success rate is lower under sustained supervision. Otherwise report
  the prespecified component outcomes and classify the combined claim as not supported or
  inconclusive, as appropriate.
- **Secondary stability criterion:** from training evaluation logs after the actor ramp has
  fully ended (after 409,600 steps), count consecutive zero-success evaluations on the
  original BC development set. Report the full curve; at least two of three runs must avoid
  a streak longer than two to meet this stability criterion. This reused set is monitoring
  evidence only and cannot replace either fresh evaluation set.
- **Reporting:** final checkpoints only, frozen normalizers, Wilson 95% intervals, per-seed
  paired discordances and exact McNemar p-values. The pooled McNemar result is descriptive
  because the same pose contexts recur across training seeds. Do not select or extend a
  checkpoint based on either new set. Report negative outcomes and all seed curves.

## Prepare and submit on VSC

These commands are documentation for the user-run VSC workflow. No VSC connection or job
submission was performed while preparing this package. The fresh set files are now
committed on `improving` (commit `182af25`). Pull them before preflight. The preparation
script reuses and validates the existing files; it refuses to overwrite a saved set:

```bash
cd "$VSC_DATA/deep_learning/project"
git pull --ff-only origin improving
bash prepare-sustained-bc-eval-sets.sh
git diff --exit-code HEAD -- \
  project-files/evaluation/stack_dev_both_sustained_bc_v1.json \
  project-files/evaluation/stack_test_both_sustained_bc_v1.json
```

Then rerun the runtime and regression gates in the activated VSC environment. The two
fresh set files must remain identical to their committed versions, and both
validator/runtime checks must pass before submission. The launchers source the targeted
[`diagnostic_environment.sh`](../project-files/scripts/diagnostic_environment.sh) filter
after loading modules and activating `.venv-aloha`.

```bash
module load PyTorch-bundle/2.1.2-foss-2023a-CUDA-12.1.1
module load Mesa/23.1.4-GCCcore-12.3.0
unset PYTHONHOME PYTHONUSERBASE
source .venv-aloha/bin/activate
source project-files/scripts/diagnostic_environment.sh
filter_diagnostic_pythonpath
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
python project-files/scripts/check_diagnostic_runtime.py
python -m pip check
python -m unittest discover -s project-files/tests -v
python project-files/scripts/validate_sustained_bc_eval_sets.py \
  --development project-files/evaluation/stack_dev_both_sustained_bc_v1.json \
  --test project-files/evaluation/stack_test_both_sustained_bc_v1.json
```

Immediately before scheduling, run the comprehensive source-artifact and lineage
validator once for all three seeds:

```bash
python project-files/scripts/validate_sustained_bc_inputs.py --phase training
```

It resolves each BC and decay-PPO directory only through its tracked `RUN_DIR` log,
checks that each baseline log names its corresponding BC run, verifies BC's required
`evaluation.json` separately from PPO's outputs, validates the referenced demonstration
datasets and provenance hashes, checks completed baseline summaries/settings, and confirms
both fresh evaluation files are valid and committed. The evaluator repeats source checks
and validates all three completed treatment runs with:

```bash
python project-files/scripts/validate_sustained_bc_inputs.py \
  --phase evaluation --train-job ARRAY_JOB_ID
```

Replace `ARRAY_JOB_ID` with the numeric master ID printed by `sbatch --parsable` after
stripping any `;cluster` suffix. Do not schedule if either phase reports an error.

If tests fail or skip, stop before submission. After all gates pass, submit the matched
three-seed training array and its dependent evaluation job:

```bash
train_job=$(sbatch --parsable train-ppo-sustained-bc.slurm | cut -d';' -f1)
eval_job=$(sbatch --parsable --dependency=afterok:"$train_job" \
  evaluate-sustained-bc.slurm "$train_job" | cut -d';' -f1)
printf 'Training array: %s\nEvaluation job: %s\n' "$train_job" "$eval_job"
```

The train array uses 4 CPUs and a 6-hour cap per seed. The dependent evaluator scores all
six final checkpoints on both fresh sets (at most 1,500 episodes / 450,000 environment
steps), writes the paired 200-pose report and applies the predeclared rule. Preserve all
stdout/stderr and source checkpoints; archive result summaries on `improving` after review.

## Verified outcome: jobs 63006616 / 63006617

The requested archive was pulled from `origin/improving` at commit `af959a3`. Training
array 63006616 completed all three seeds; dependent evaluation job 63006617 wrote the
development and locked-test summaries. The locked file
[`stack_test_both_sustained_bc_v1.json`](../project-files/evaluation/stack_test_both_sustained_bc_v1.json)
has SHA-256
`d053864863f57e961795fa89fb8207561c349e4170971b1ceb93272d13459f53`. Independent local
checks reproduced this digest and confirmed that the evaluation summary and analysis
report cite it. All six per-policy outputs cite the locked evaluation-set path and contain
200 ordered episodes; their model paths match the run directories recorded in the summary
and end in `final_model.zip`.
Outcome arrays were compared episode by episode against their matched decay run and the
locked pose ordering. Every baseline scored 0/200; all discordances favored sustained BC.

| Seed | Decay baseline | Sustained BC | 95% Wilson interval | Paired wins (T/B) | Exact McNemar p |
|---|---:|---:|---:|---:|---:|
| 0 | 0/200 (0%) | 198/200 (99%) | 96.43–99.73% | 198/0 | 4.978e-60 |
| 1 | 0/200 (0%) | 192/200 (96%) | 92.31–97.96% | 192/0 | 3.186e-58 |
| 2 | 0/200 (0%) | 176/200 (88%) | 82.77–91.80% | 176/0 | 2.088e-53 |

The mean across the three seed-specific rates is 94.33% (566/600). All three seeds meet
the >=80% viability criterion, all three improve by at least 20 percentage points with
paired p<0.05, and no seed regresses. The preregistered primary decision is supported.
The pooled exact test is not a three-seed population estimate: it is descriptive because
the same 200 contexts recur across seeds. The inferential unit for the design remains the
three training seeds, not 600 independent poses.

The archived `.out` files were parsed into all 103 held-out development evaluations per
run (at 50,000-step intervals through 5.10M, plus the final evaluation at 5.12M), with 618 records total. The full
curves for evaluation success, BC coefficient, actor LR scale, BC MSE, explained variance,
and approximate KL are stored in
[`training-curves.csv`](../results/sustained-bc-locked-test-63006617/training-curves.csv)
and plotted in
[`training-curves.svg`](../results/sustained-bc-locked-test-63006617/training-curves.svg).
They can be regenerated from the tracked SLURM output logs and the saved 50,000-step eval
frequency with
[`export_sustained_bc_curves.ps1`](../project-files/scripts/export_sustained_bc_curves.ps1).
The held-out development success is measured on the reused original BC development poses;
it is monitoring evidence, not the locked-test score.

All three sustained runs reproduce the same early collapse pattern. At the 250,000-step
evaluation,
after the actor LR ramp began, development success was 0/50, 0/50, and 1/50 (2%) for
seeds 0, 1, and 2. At that point the sustained coefficient was 1.0, actor LR scale was
0.22, and explained variance was 0.897, 0.774, and 0.902. This is not consistent with an
initial collapse caused solely by the coefficient decaying, nor does the high explained
variance support a simple weak-critic explanation. Each run first returned to >=80%
development success at approximately 1.40M, 1.80M, and 3.00M steps, respectively. Their
decay baselines remained at 0% on the final development evaluation. Recovery is late and
seed-dependent; sustained supervision improved the long tail and final retention, but it
did not prevent the early hand-over collapse.

**Timestamp audit note:** the stdout `eval/` tables do not print their own environment
step. An initial curve export associated each evaluation with the next rollout's
`total_timesteps` row, shifting timestamps by up to one 2,048-step rollout. The corrected
export assigns the callback's configured 50,000-step absolute schedule and the final
5.12M evaluation; success metrics and conclusions are unchanged. Recovery times above
refer to the corrected schedule and are intentionally rounded to the evaluation cadence.

The preregistered post-ramp stability criterion was applied to evaluations strictly after
409,600 steps. The longest consecutive zero-success streaks were 1, 1, and 4 evaluations
for sustained seeds 0, 1, and 2. Thus two of three runs avoid a streak longer than two,
and the secondary criterion passes at its declared two-of-three threshold. The seed-2
streak is retained as a meaningful adverse result.

The 34 treatment failures counted across the three seed-specific tests (2, 8, and 24)
all timed out at 300 steps. Because each seed reuses the same pose set, these are
seed-episode failures, not necessarily 34 unique contexts. Thirty never exceeded maximum
stage 2; four reached stage 3 but not the success stage 4. From the corresponding locked
pose records, the 34 failures comprise 20 with absolute yaw <=15 degrees, 10 at 15–30
degrees, and 4 above 30 degrees; absolute movable-cube offsets averaged 2.73 cm in X and
4.68 cm in Y, while target offsets averaged 1.91 cm in X and 7.09 cm in Y. These small,
repeated counts are descriptive and do not establish which feature caused failure.
The archived episode JSON does not contain terminal contact, gripper-open, or release
predicates, so those requested terminal-predicate counts cannot be reconstructed. It also
does not contain checkpoint bytes or SHA-256 hashes. The output validates the `final`
label and exact VSC `final_model.zip` paths recorded by the trainer/evaluator, but bytewise
checkpoint identity cannot be independently rehashed from this archive. No locked-test
checkpoint selection or tuning was performed.

The next research direction should target the early hand-over, because `bc_decay=1.0`
improved recovery and final performance without changing the 250,000-step collapse. A
separate preregistered comparison should alter one hand-over factor—most directly, a
longer or smoother actor LR ramp—while retaining the sustained-BC schedule and all other
settings. Use fresh development and locked test sets, preserve the current checkpoints,
and evaluate the early collapse, recovery time, late zero streaks, and final paired
performance. This is a recommendation only; no follow-up experiment has been implemented
or scheduled.
