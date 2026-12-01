# Preregistered proposal: longer actor LR hand-over under sustained BC

**Status: design only.** No training code, launcher, evaluation set, or job submission has
been created for this experiment. Basis: code and archived results at commit `cf52d62`,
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
and final-only paired evaluation. Run the existing miniature BC-to-PPO train/evaluate
fixture with a small synthetic environment budget and `actor_lr_ramp_rollouts=400`; verify
exact initial BC-policy reproduction, metadata, frozen normalization, output hashes, and
successful final checkpoint loading/evaluation. These are required future gates, not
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
