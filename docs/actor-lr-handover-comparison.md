# Preregistered proposal: longer actor LR hand-over under sustained BC

**Status: completed; preregistered combined adoption criterion not supported.** The protocol
was fixed at commit `5180e21`; the intervention changed only the actor LR ramp from 100 to
400 rollouts. Jobs 63025329/63025330 completed. The results and limits are recorded below.
Scientific basis: code and archived results at commit `cf52d62`,
including array 63006616, evaluation job 63006617, and the verified analysis in
[`sustained-bc-comparison.md`](./sustained-bc-comparison.md). Keep this protocol fixed
before generating the new pose files or training.

## Question and hypothesis

Does extending only the actor learning-rate ramp from 100 to 400 PPO rollouts reduce the
early collapse and shorten recovery while retaining final random-yaw performance, when
PPO is initialized from the same BC actors and trained with sustained BC (`bc_coef=1.0`,
`bc_decay=1.0`)?

The hypothesis is that a slower actor update during the high-risk hand-over will limit
the initial loss of BC behavior. It may also delay recovery or reduce late full-rate
training because the total budget stays fixed. The 400-rollout duration is a single
prospective dose chosen as a fourfold extension of the 100-rollout schedule; it is not an
optimized or literature-derived optimum.

## Schedule audit and expected exposure

In [`train_ppo_from_bc.py`](../project-files/agents/train_ppo_from_bc.py),
`actor_lr_scale()` computes `min(1, (k + 1) / R)` after critic warm-up, where `k` is the
number of post-warm-up optimizer rollouts already completed and `R` is
`actor_lr_ramp_rollouts`. The optimizer has separate actor/log-std and critic parameter
groups. The critic group retains the scheduled PPO learning rate; the actor group uses
that rate multiplied by `actor_lr_scale`. During warm-up the actor and log standard
deviation are excluded from the loss and asserted unchanged. The coefficient for the BC
loss is independent of this ramp.

With four environments and `n_steps=512`, one PPO rollout is 2,048 environment steps.
The unchanged 100-rollout critic warm-up therefore ends at 204,800 steps. The first
actor-training rollout follows it. A 100-rollout ramp reaches full actor LR at 409,600
steps; a 400-rollout ramp reaches full actor LR at **1,024,000 steps**. The actor scale
advances by 0.0025 per trained rollout for the proposed schedule, rather than 0.01. The
ramp occupies 819,200 interactions (16% of the fixed 5.12M budget), versus 204,800 (4%)
for the current schedule. After it completes, 4.096M interactions remain at full actor
LR, compared with 4.7104M for the 100-rollout ramp. These counts include the fixed
critic-only phase in the total budget.

The implementation ramps the optimizer's step size; Adam moments still accumulate on
the gradients it receives. This intervention is therefore not equivalent to freezing
the actor for longer or scaling the policy/BC losses. The existing sustained-BC runs
showed 0/50, 0/50, and 1/50 at the scheduled 250k development evaluation and recovered
to >=80% at approximately 1.40M, 1.80M, and 3.00M steps. A 400-rollout ramp ends before
the previous first recovery, while remaining active through the entire observed collapse
window. This makes the duration a defensible test of the hand-over timing. It also leaves
less full-rate training within the same budget, which is an explicit trade-off.

## Experimental arms and held-fixed settings

Use the same three seeds, 0/1/2, in each arm. The treatment has three new PPO runs from
the exact BC seed checkpoints used by job 63006616. The matched control is the preserved
final sustained-BC run from 63006616 for each seed. Do not initialize treatment from the
existing sustained PPO checkpoint. Do not alter source demonstrations, BC split, BC
actor, frozen normalizer, environment, reward, configuration, or PPO seed.

| Setting | Treatment | Matched control |
|---|---|---|
| BC source/checkpoint and normalizer | Same seed-matched BC run used by 63006616 | Existing 63006616 continuation from that BC run |
| Critic-only warm-up | 100 rollouts | 100 rollouts |
| Actor LR ramp | **400 rollouts** | 100 rollouts |
| BC coefficient and decay | 1.0 and 1.0 | 1.0 and 1.0 |
| Training budget | 5,120,000 absolute environment steps | 5,120,000 absolute environment steps |
| PPO, reward, environment, observation normalization | Unchanged from 63006616 | Unchanged archived comparator |
| Training evaluation | Same original BC held-out set, 50,000-step callback frequency | Same original BC held-out set, 50,000-step callback frequency |

The three treatment BC sources are identified by the 63006616 logs and recorded in the
checkpoint manifest. The existing sustained comparators are the seed-matched final
checkpoints for job 63006616. The old decay runs are not an arm in this comparison; they
remain historical context and are not needed to answer the one-factor question.

## Evaluation schedule and data handling

Recovery and curve comparisons use the existing original BC held-out development poses,
50 episodes, at the same **absolute environment-step schedule** for both arms. Preserve
the 50,000-step evaluation frequency. Compare pointwise at identical `eval_log.csv`
timesteps, including the final evaluation at 5,120,000. Use no ramp-relative x-axis for
decision calculations, do not interpolate between evaluations, and do not compare only
the period after each arm's ramp. If any future run has missing or mismatched evaluation
timestamps, mark the recovery comparison incomplete and repair the logging/analysis path
before interpreting it.

For fresh final evaluation, reserve:

| Role | Seed | Proposed file | Count |
|---|---:|---|---:|
| Development | **20261212** | `stack_dev_both_yaw_actor_ramp400_v1.json` | 50 |
| Locked test | **20261213** | `stack_test_both_yaw_actor_ramp400_v1.json` | 200 |

Use the existing both-cubes-random yaw ranges: movable X +/-5 cm, Y +/-10 cm, yaw +/-45
degrees; target X +/-4 cm, Y +/-10 cm; minimum cube separation 10 cm. Generate once with
the pinned `make_eval_set.py`, confirm the two files are disjoint, validate counts/ranges,
commit them to `improving`, and record their SHA-256 values before training starts. The
fresh sets are only for evaluating final checkpoints; neither may drive checkpoint
selection, early stopping, training, or hyperparameter changes. The training callback
continues to use the original BC held-out set for comparability with 63006616.

At the end, score the three treatment final checkpoints and the three matched existing
63006616 final checkpoints on both fresh sets (six policies x 250 poses = 1,500 episodes
maximum). Use deterministic actor means and each run's frozen saved normalizer. Report
per-seed successes, Wilson 95% intervals, paired discordances, and exact McNemar p-values
on identical poses. Treat the pooled comparison as descriptive because each training
seed is scored on the same poses. Final checkpoints only; do not score `best_model.zip`
as the test result and do not choose a checkpoint based on either fresh set.

## Preregistered quantitative criteria

Calculate each seed separately and use absolute environment steps. The `eval/success_rate`
curve has 50 episodes, so one episode is two percentage points. Preserve all per-seed
curves and report counts as well as rates.

1. **Initial collapse severity:** define the early hand-over window as scheduled
   evaluations from 204,800 through 614,400 steps, inclusive. For each arm/seed calculate
   the minimum development success rate in this fixed window. A material reduction in
   collapse requires the 400-ramp minimum to exceed its matched 100-ramp minimum by at
   least **20 percentage points in at least two of three seeds**. If the 400-ramp minimum
   remains <=10% in at least two seeds, classify the severe early collapse as persisting.
   These conditions can both fail or be mixed; report both without relabeling thresholds.
2. **Recovery time:** recovery is the first scheduled absolute step after 204,800 at which
   development success is >=80% (40/50 or more). If never reached, record right-censored
   at 5,120,000 and state that it was not reached. The treatment supports faster recovery
   only if at least two of three seeds reach this threshold at least **20% earlier in
   absolute steps** than their matched 63006616 control and the median paired recovery
   time is at least 20% shorter. Do not use best or smoothed curves.
3. **Training stability:** strictly after the common absolute step 1,024,000 through
   5,120,000, count the longest consecutive run of zero-success evaluations on the same
   50-pose BC development set. The arm passes if at least two of three seeds have no
   streak longer than two evaluations. Report matched-control and treatment streaks and
   every zero-success episode in the curves. This common window is post-ramp for both
   schedules.
4. **Final performance retention:** on the fresh 200-pose locked test, at least two of
   three treatment seeds must achieve >=80%. For each matched seed, the treatment may not
   be more than **10 percentage points below** its 63006616 comparator. Otherwise final
   retention fails. Report each exact paired test, regardless of statistical
   significance. The fresh development test is a separate descriptive final check and
   cannot replace the locked test.

Call the 400-ramp intervention **supported for adoption** only if criteria 1's material
collapse reduction, criterion 2's faster recovery, criterion 3's stability rule, and
criterion 4's final retention all pass. Otherwise report the criteria independently;
do not tune the ramp or extend training using these test results. A pass establishes
evidence for this schedule at these seeds and task distribution, not an optimal ramp or a
general guarantee across tasks.

## Data integrity, provenance, and pre-run engineering gates

Use [`actor-lr-ramp400-checkpoint-provenance.json`](../experiments/manifests/actor-lr-ramp400-checkpoint-provenance.json)
to track the six existing final PPO model/normalizer pairs and the three BC source pairs.
The archived analysis at cf52d62 historically verifies the final PPO paths and filenames,
not their bytes. The training stdout contains historical SHA-256 lines for the BC source
model, normalizer, and config; those are explicitly distinguished in the manifest and
must be rehashed from the current VSC files. No SHA-256 for the existing PPO final models
or normalizers was archived. On VSC, check each logged run path and execute
`sha256sum "$run/final_model.zip" "$run/vecnormalize.pkl"` for every BC, sustained
comparator, and decay comparator before any new training or evaluation. Record the
resulting new hashes and UTC time in the manifest; do not substitute historical path
identity for a content hash. After the candidate finishes, record its `RUN_DIR`, job ID,
and final model/normalizer digests there as well.

Before a future submission, extend the sustained-BC input validator and miniature tests
for the `actor_lr_ramp_rollouts=400` configuration; the current validator is specific to
the earlier 100-rollout study and reserved seeds 20261210/11. The future preflight must
resolve every source by its unique tracked `RUN_DIR`, verify all six source-lineage
relationships (BC to old comparator and BC to candidate), confirm source/config/model/
normalizer/checkpoint files and hashes, check final old comparator summaries, ensure the
new evaluation sets are committed and valid, and assert treatment metadata records
100 warm-up, 400 ramp, BC 1.0/1.0 and 5.12M steps. The evaluator preflight must resolve
only the three candidate runs and the three fixed comparators, verify the same six
artifacts, and refuse a locked-set digest mismatch.

Use the established VSC environment checks before any batch submission:

```bash
python project-files/scripts/check_diagnostic_runtime.py
python -m pip check
python -m unittest discover -s project-files/tests -v
```

Require the pinned dependency guard, clean `pip check`, and the complete test suite with
zero skips. Add and run tests that cover the exact 400-step scale sequence, unchanged
actor/log-std through 100 critic-only rollouts, 400-rollout ramp completion at 1.024M,
continued BC coefficient 1.0, correct absolute eval timestamps, artifact/lineage checks,
and final-only paired evaluation. Run the miniature BC-to-PPO train/evaluate fixture with
`critic_warmup_rollouts=100`, `actor_lr_ramp_rollouts=400`, two environment steps per
rollout, and 1,002 total steps: 100 critic-only updates, all 400 actor-ramp updates, and
one full-rate actor update. Assert warm-up logs have `critic_warmup=1`, actor LR scale 0,
BC coefficient 0, and no BC MSE; assert every actor update has warm-up off, BC coefficient
1.0, finite BC MSE, and the expected ramp scale through full-rate and the post-ramp update.
Also verify exact initial BC-policy reproduction, metadata, frozen normalization, output
hashes, and successful final checkpoint loading/evaluation. These are required future gates, not
checks run for this design-only change. Because the current evaluation-set validator
hard-codes the old filenames and seeds, add an experiment-aware set/provenance validator
and use that new validator for the 20261212/13 files; do not pass these names to the old
hard-coded validator. Do not submit a job unless every gate passes.

## Compute and limitations

Training requires 3 x 5.12M = **15.36M environment steps** and three CPU array tasks. Use
the same VSC caps already used for this study: 4 CPUs and at most 6 hours per seed task.
Final evaluation covers up to 1,500 episodes / 450,000 environment steps; reserve the
established 1 CPU, 8 GB, 4-hour evaluator allocation. No new expert demos or BC fitting
are needed. Commit concise JSON/CSV summaries and evaluation logs, not model archives or
checkpoints; keep those on VSC. Preserve all existing run artifacts and results.

The outcome has only three policy-training seeds, and the new development set has 50
poses. Even large apparent differences may be seed-sensitive; per-pose intervals do not
capture between-training-seed uncertainty. The fixed budget gives the longer-ramp arm
614,400 fewer full-actor-LR interactions, so improved early behavior without higher final
scores is a plausible outcome. The 400-rollout choice is a single controlled point, not
a dose-response study. The evaluation remains state-based, uses the scripted expert's
training distribution, and tests one randomization regime; it does not establish camera,
physical-robot, or broader task performance.

## Implemented files and VSC procedure

Implementation files are [`train-ppo-actor-lr-ramp400.slurm`](../train-ppo-actor-lr-ramp400.slurm),
[`prepare-actor-lr-ramp400-eval-sets.sh`](../prepare-actor-lr-ramp400-eval-sets.sh),
[`preflight-actor-lr-ramp400.sh`](../preflight-actor-lr-ramp400.sh), and
[`evaluate-actor-lr-ramp400.slurm`](../evaluate-actor-lr-ramp400.slurm). The new validators
are `validate_actor_lr_ramp400_eval_sets.py` and `validate_actor_lr_ramp400_inputs.py`;
the last checks all three BC→63006616 and BC→candidate lineages, source/model/normalizer
hashes, exact config inheritance, frozen normalizers, logged original evaluation sets,
and the 50k absolute callback schedule. The evaluation analyzer enforces the registered
criteria and refuses mismatched test-set hashes. The read-only VSC hash collector records
the existing BC, 63006616 sustained, and 62909317 decay model/normalizer hashes, plus
candidate hashes when given a completed training job ID. It writes a new timestamped JSON
snapshot and never rewrites checkpoint files. Preparation fixes the informational
`created` field to the preregistration date so repeated seeded generation is byte-stable;
the pose draws and ranges remain the reserved protocol values.

The following records the VSC procedure that was executed for this completed comparison.
It is retained for reproducibility and must not be rerun as a new experiment. The
generated sets have since been consumed once as the locked test.

```bash
cd "$VSC_DATA/deep_learning/project"
git pull --ff-only origin improving
unset SLURM_GET_USER_ENV SLURM_EXPORT_ENV
./prepare-actor-lr-ramp400-eval-sets.sh
git add project-files/evaluation/stack_dev_both_yaw_actor_ramp400_v1.json \
        project-files/evaluation/stack_test_both_yaw_actor_ramp400_v1.json
git commit -m "Add actor LR ramp 400 evaluation sets"
git push origin improving
./preflight-actor-lr-ramp400.sh
sbatch --export=ALL train-ppo-actor-lr-ramp400.slurm
squeue -u "$USER" -o "%.18i %.9P %.24j %.8T %.10M %.6D %R"
# Replace TRAIN_JOB with the returned array master job ID.
TRAIN_JOB=12345678
squeue -j "$TRAIN_JOB"
sacct -j "$TRAIN_JOB" --format=JobID,JobName%32,State,Elapsed,ExitCode
tail -f "ppo-actor-lr-ramp400-${TRAIN_JOB}_0.out"
python project-files/scripts/validate_actor_lr_ramp400_inputs.py \
    --phase evaluation --train-job "$TRAIN_JOB"
sbatch --export=ALL evaluate-actor-lr-ramp400.slurm "$TRAIN_JOB"
squeue -u "$USER" -o "%.18i %.9P %.24j %.8T %.10M %.6D %R"
```

The three training tasks each required 4 CPUs and a 6-hour cap. Evaluation used 1 CPU,
8 GB, and a 4-hour cap. The preflight runs the dependency guard, `pip check`, the full
unit suite with zero skips through `project-files/scripts/run_unittest_gate.py`, set
validation, comprehensive all-seed lineage validation, and the existing-artifact
SHA-256 collector before submission. The final evaluator
repeats provenance checks, records candidate checkpoint hashes, evaluates both arms on
both fresh sets, writes the preregistered paired analysis, and exports all six success
curves to `training-curves.csv` with their absolute callback steps. Never run these commands
from an unfiltered Python module environment; the launchers use the established
`diagnostic_environment.sh` filtering procedure.

## Verified outcome — jobs 63025329/63025330

The three 100-ramp controls and three 400-ramp treatments were scored on the same
200-pose locked set, SHA-256
`0ad39b3b38d8c36797c7730b8fc45c0a2caa43db2f6cfe4259a40e163f313a03`. Independent parsing
recomputed the per-seed counts, Wilson intervals, paired discordances, and exact McNemar
values from all six ordered outcome files. The archive's common set path/hash agree, and
the saved `start_xy` values match the locked pose sequence for every policy.

| Seed | 100-ramp control | 400-ramp treatment | Treatment-only / control-only | Exact McNemar p |
|---:|---:|---:|---:|---:|
| 0 | 190/200 (95.0%; Wilson 91.04–97.26%) | 194/200 (97.0%; 93.61–98.62%) | 10 / 6 | 0.4545 |
| 1 | 193/200 (96.5%; 92.95–98.29%) | 198/200 (99.0%; 96.43–99.73%) | 7 / 2 | 0.1797 |
| 2 | 178/200 (89.0%; 83.91–92.62%) | 196/200 (98.0%; 94.97–99.22%) | 21 / 3 | 0.000277 |
| **Mean / total** | **561/600 (93.5%)** | **588/600 (98.0%)** | **38 / 11** | Per-seed tests above |

The 400-ramp final-score gain is +27/600 outcomes (+4.5 percentage points descriptive).
Because all six policies share the same poses, the pooled rate is not an independent-sample
test. The locked test supports final performance retention: all three treatment seeds
exceed 80%, and no matched treatment is more than 10 percentage points below its control.

| Preregistered criterion | Verified result | Decision |
|---|---|---|
| Initial collapse reduction | Minimum development success in the 204,800–614,400-step window was 0% for every treatment seed; 0/3 seeds gained 20 points over control | **Failed; severe collapse persists** |
| Faster recovery | First >=80% development success: 2.25M / 1.95M / 2.35M steps for treatment vs 1.40M / 1.80M / 3.00M for control. Only 1/3 recovered >=20% earlier; median censored-time ratio 1.083 | **Failed** |
| Training stability | Longest zero-success streak strictly after 1.024M: 0 / 0 / 1 evaluations | **Passed (3/3)** |
| Final performance retention | 97% / 99% / 98%; all >=80%, all paired differences >=-10 points | **Passed (3/3)** |
| Combined adoption rule | Collapse reduction and faster recovery are required and both failed | **Not supported** |

The curve artifact contains 103 evaluations per run (618 rows total) at matched absolute
50,000-step checkpoints through 5.12M. Recalculation from the archived CSV reproduces the
recovery and stability results above. Final development scores (100%, 100%, 100% treatment;
98%, 100%, 92% control) are descriptive only. Full episode JSON, analysis JSON, curve CSV,
job logs, and VSC provenance snapshot are in
[`results/actor-lr-ramp400-locked-test-63025330`](../results/actor-lr-ramp400-locked-test-63025330),
[`results/actor-lr-ramp400-development-63025330`](../results/actor-lr-ramp400-development-63025330),
and [`results/actor-lr-ramp400-provenance-evaluation-63025330.json`](../results/actor-lr-ramp400-provenance-evaluation-63025330.json).

The VSC provenance snapshot records SHA-256 and byte sizes for all six candidate final
models/normalizers, and the evaluation records point to those `final_model.zip` paths.
The checkpoint bytes remain on VSC, so those hashes were not independently recomputed on
this local archive. Episode files record the common evaluation-set path and `start_xy` but
not every target/yaw field; full pose identity is supported by the set hash/path and
evaluator lineage, while local episode-level cross-checking is limited to archived X/Y.
These are archival limits, not grounds to discard the reported outcome.

## Next proposal

The next capability study is preregistered as a design in
[`ood-generalization-expansion.md`](./ood-generalization-expansion.md). It tests a 1.5x
expansion of movable and target positions, a separate square-cube yaw symmetry/observation
stress, and their combination on matched fresh contexts. It includes the scripted expert
and all six final policies. No sets or jobs have been created for that study.

## Retrospective yaw description of sustained-BC failures

The existing 63006617 pose file and per-episode JSONs were aligned by episode index and
checked against each recorded `start_xy`. Across the three policies there are 34 failed
seed-episodes among 600 evaluations, corresponding to 32 distinct pose indices with at
least one failure. The descriptive absolute-yaw breakdown is:

| Absolute movable-cube yaw | Test poses (episodes across 3 seeds) | Failures | Failure rate | Failed max stage 2 / 3 | Mean abs movable X / Y offsets (cm) | Mean abs target X / Y offsets (cm) |
|---|---:|---:|---:|---:|---:|---:|
| 0–15° inclusive | 71 (213) | 20 | 9.4% | 18 / 2 | 2.84 / 4.64 | 1.98 / 7.22 |
| >15–30° inclusive | 63 (189) | 10 | 5.3% | 8 / 2 | 2.83 / 3.87 | 1.48 / 6.83 |
| >30–45° | 66 (198) | 4 | 2.0% | 4 / 0 | 1.99 / 6.94 | 2.65 / 7.11 |

All 34 ended at the 300-step episode limit. Overall, 30 failed episodes reached maximum
stage 2 and four reached stage 3; no failed episode recorded a non-null physics/reach
failure reason. Among failures, mean absolute movable offsets were 2.73 cm X and 4.68 cm
Y; target offsets averaged 1.91 cm X and 7.09 cm Y. These repeated seed-episodes are not
independent pose contexts, and their distribution does not support a causal claim that
yaw caused failure. The records contain overall success, maximum stage, timeout/failure
field, steps, final XY error, and final cube height. Individual terminal predicate flags
(support, position, height, tilt, speeds, gripper opening, robot clearance) were not
archived, so they cannot be counted retrospectively. The executable descriptive analysis
is [`analyze_sustained_bc_yaw_failures.py`](../project-files/scripts/analyze_sustained_bc_yaw_failures.py).
