# LIVE_STATE.MD — operational snapshot

> Reconcile this file when verified state changes. It is not a session log. Keep experimental evidence in `RESEARCH_JOURNAL.md` only after a run produces new verified results.

## Task status

**LOCAL ENGINEERING GATES PASS; NO VSC JOB SUBMITTED.** The paired pose set remains locked at SHA-256 `9f8e80b9260f65ffd7c83626cf94e2bfb6cb34bcaec72fab364c8322ac9b35a3` (commit `64d34f4`; never regenerate/change). VSC jobs 62999272 and 63002611 failed on inference loading, not on model performance: the first exposed incompatible optimizer restoration, the second an unsupported `device` policy-constructor kwarg. The SB3 2.4.1 inference loader now strictly restores policy weights only, resolves and places the policy with SB3's device API, and leaves each saved normalizer frozen. An isolated pinned local environment passed all 41 project tests with zero skips, including a one-group BC checkpoint and two-group `BCRegularizedPPO` checkpoint, deterministic action parity, strict-weight rejection, and the complete miniature diagnostic with all 12 policies, scripted expert, 26 one-step simulator episodes, JSON outputs and final-summary validation. The BC+PPO smoke also completed four paired episodes. These are engineering fixtures, not research results; neither VSC checkpoint artifacts nor training were used.

The separate `user env retrieval failed requeued held` scheduler error remains unconfirmed: local files have no matching scheduler record or submit-shell values. Unsetting `SLURM_GET_USER_ENV`/`SLURM_EXPORT_ENV` and requesting `--export=ALL` is a mitigation, not a proven fix. The separately reported Flatpak/libmount incompatibility also has no exact command/stderr or host library details in this checkout; do not conflate it with the Python failures. No VSC access or submission was performed. After the user's host/scheduler errors are independently clarified, follow the guarded preflight → BC+PPO smoke → full diagnostic commands in `docs/yaw-failure-diagnostic.md`. Full diagnostic cap remains 1,300 episodes / 390,000 steps / 1 CPU / 8 GB / 4 hours.

## Verified continuation result (2026-11-26)

- Branch is `improving`; repository work must remain on this branch.
- Continuation job `62901553` extended only seed 2 from PPO job `62884078` by 2,048,000 interactions, for 5,120,000 total.
- Its 50-pose development curve began at 0% at 3,123,200 total timesteps, first reached 80% (40/50) at 3,772,416, and ended at 96% (48/50) at 5,120,000. Recovery was gradual and nonmonotonic.
- Paired test job `62901554` scored 175/200 (87.5%, Wilson 95% CI 82.20–91.39%) versus 1/200 (0.5%, 0.09–2.78%) for the preserved baseline. Discordant pairs: 174 continuation-only, 0 baseline-only; exact McNemar p=`8.35238971903811e-53`.
- Both predeclared 80% criteria were met for this one continued seed. This is an **extended-training** result; it is not an equal-budget result and does not revise the prior three-seed, 3.072M-per-seed scores (98%, 82.5%, 0%). See journal J-008 and `docs/both-random-yaw-comparison.md`.
- Source outputs and archive are committed: `ppo-continue-new-62901553_2.out`, `test-both-s2-continue-62901554.out`, and `results/final-test-both-vsc39425-seed2-continuation-62901554/`.

## Previous experiment: both-random yaw comparison

- Jobs 62909311/12 passed expert validation at 100/100 each; jobs 62909313/14 collected 588/600 yaw and 591/600 zero-yaw usable demonstrations, both above the 570 gate. Final paired test job 62909319 used test-set SHA-256 `70870576c35584c397af07e5d60b1bda6410b660660ba6881962712ed9cf7a6d`.
- On the shared 200-pose test, yaw seeds 0/1/2 scored 0/200 each; zero-yaw seeds scored 46/200, 91/200, and 35/200. Pooled: yaw 0/600 (0%; Wilson 95% CI 0-0.64%), zero-yaw 172/600 (28.7%; 25.2-32.4%). All three paired seed comparisons favored zero-yaw; pooled exact McNemar p=`3.3409558876152446e-52`.
- All yaw seeds ended at 0/50 development success and had longest post-ramp zero-success streaks of 89, 95, and 61 evaluations. Zero-yaw ended at 5/50, 18/50, and 12/50 with streaks 16, 15, and 25. No seed passed the stability rule; neither arm met the >=2/3 seed development/test threshold.
- Decision: the comparison does not support yaw randomization under this BC-to-PPO recipe. Seed 20261207 was subsequently used for the retention diagnostic (J-011); that pose set is now diagnostic, not untouched. Keep reward redesign separate; any further question needs its own preregistration. Next unused seed: 20261208. See J-010 in `RESEARCH_JOURNAL.md`.

## Yaw retrospective and diagnostic implementation

- **Verified diagnosis:** yaw BC scored 27/50, 7/50, 24/50 on the shared yaw-randomized development set before PPO; zero-yaw BC scored 0/50, 1/50, 0/50. Despite this, all yaw PPO seeds scored 0/200 on the paired final test and stayed at 0/50 development success. Of 600 yaw test failures, 420 reached stage 3 (`on_target`); all timed out at 300 steps, and 347/420 ended within final XY/Z success tolerances. The archived per-episode JSONs do not retain the terminal release/contact/tilt/velocity predicates, so the precise failure condition is unknown.
- The expert does not read quaternion or cube angular velocity directly, but it does use contacts/physical state and has hidden phase/waypoint memory. Quaternion sign is canonicalized; exact per-run `VecNormalize` moments and normalized clipping rates cannot be recovered from local artifacts.
- **Implemented tooling:** [yaw_failure_diagnostic.py](../../project-files/scripts/yaw_failure_diagnostic.py) prepares 50 paired positions/targets at zero and random yaw using seeds 20261208/20261209, then evaluates all 12 yaw/zero × BC/PPO × seeds 0–2 checkpoints and the scripted expert in one invocation. It records terminal predicates, per-episode quaternion clipping, per-seed paired outcomes, and phase-conditioned nearest-neighbor expert-action disagreement. Workflow and budget are documented in [yaw-failure-diagnostic.md](../../docs/yaw-failure-diagnostic.md); details are in J-014.
- **VSC execution package:** the `preflight` command verifies all 12 saved model/config/metadata/normalizer artifacts, source-BC lineage, dataset existence/hash, environment configs and loadability/settings of frozen normalizers without running episodes. [run-yaw-failure-diagnostic.slurm](../../run-yaw-failure-diagnostic.slurm) checks saved paths again and performs one batched evaluation. The exact VSC setup/tests/pose-commit/preflight/submit sequence is in [yaw-failure-diagnostic.md](../../docs/yaw-failure-diagnostic.md).
- **Preflight-only SLURM launcher:** [preflight-yaw-failure-diagnostic.slurm](../../preflight-yaw-failure-diagnostic.slurm) runs the full targeted suite (fails if any test is skipped), verifies the twelve run artifacts and normalizers/datasets, generates or validates the paired pose JSON, and prints PASS/FAIL with nonzero failure status. It preserves module-added `PYTHONPATH` entries. It commits nothing and submits no follow-up jobs.
- **Status and limits:** job 62988306 failed before tests/preflight completed due to the overwritten `PYTHONPATH`; job 62988744 later passed. Diagnostic job 62988784 exposed the quaternion-slice bug, corrected before BC smoke 62989253. Full job 62989290 failed during result serialization. Job 62999272 progressed through yaw BC seeds 0–2 then failed on yaw PPO seed 0 while restoring incompatible optimizer groups. Its outputs are incomplete and provide no experimental evidence. Optimizer-independent policy loading is implemented and covered locally; dual BC/PPO smoke is prepared but not yet run on VSC. The separate Slurm user-environment hold is not diagnosable from committed local artifacts. No jobs were submitted by this agent; user must submit manually.

## Latest experiment: PPO behavior-retention diagnostic

- Protocol: `docs/ppo-finetuning-retention-diagnostic.md`; results and decision in J-011. Constant `bc_decay=1.0` versus matched `bc_decay=0.99`, jobs 62920696/62920697, test seed 20261207 (200 poses, SHA-256 `625ae494ac112b935036d735da23289d23ac72dd90a68a7951ebfe4f6b130080`).
- Execution completed for all three training seeds and all six final model evaluations. Final held-out rates: decay 99%, 100%, 96%; persistent 99.5%, 99.5%, 99%. Final-ten-rollout BC MSE fell by 99.40%, 99.46%, 99.23%; all seeds meet the action-MSE criterion. Paired success differences do not meet the preregistered criterion (seed 1 favors decay; pooled exact McNemar p=0.1796).
- Initial BC success logged on its 50-pose yaw-randomized development set was 0/50, 1/50, 0/50, so it cannot be compared directly with the zero-yaw locked test. Held-out per-episode diagnostics show remaining failures at stages 1–3; see J-011 for counts and limits.
- Decision: do not adopt persistent loss as an established stacking-success fix. The BC-baseline follow-up is complete (job 62953591); it evaluated BC, decay, and persistent PPO on the same already exposed set with deterministic actions and frozen per-run normalizers. See J-012 for results and limits. Any later test claim requires new poses.

## Completed VSC BC baseline follow-up evaluation

- Evaluation job `62953591` scored all three original BC final checkpoints alongside their matched decay and persistent-loss PPO final checkpoints, using the same frozen normalizers and 200 poses per policy. No training was submitted for this follow-up.
- Archive: `eval-ppo-bc-retention-bc-diagnostic-62953591.out`, empty `.err`, and `results/ppo-bc-retention-bc-diagnostic-62953591/` (nine per-pose JSONs, `summary.json`, and `phase_metrics.json`). The evaluation set is seed 20261207, SHA-256 `625ae494ac112b935036d735da23289d23ac72dd90a68a7951ebfe4f6b130080`; it was previously used by job 62920697 and is not an untouched test.
- Scores (BC / decay / persistent): 91/200, 11/200, 53/200 / 198/200, 200/200, 192/200 / 199/200, 199/200, 198/200. All BC policies grasped all poses; 371/600 BC episodes stopped after lift-clear but before target placement. Paired tests and Wilson intervals are in `phase_metrics.json`.
- Local verification confirmed 200 episodes per policy, matching ordered start poses across each seed's policies, paired discordant counts matching the summary, and empty stderr. These are diagnostic results only. No further VSC work is authorized or requested; any new experiment needs preregistration, fresh poses, and explicit user approval.

## Local execution state

- Audit environment: isolated Python 3.11.9 with torch 2.1.2+cpu, NumPy 1.25.1, stable-baselines3 2.4.1, Gymnasium 1.0.0, MuJoCo 3.8.1 and dm-control 1.0.41. `pip check` passed and `scripts/check_diagnostic_runtime.py` reported all pins matched.
- Complete local suite: `python -m unittest discover -s project-files/tests -v` — 41 run, 41 passed, 0 failed, 0 skipped. The miniature integration used generated SB3 checkpoints and `PPO.learn` was guarded to fail if invoked. It wrote all 13 per-policy outputs and a validated summary; the actual dual-checkpoint smoke wrote and validated its BC/PPO outputs.
- Diagnostic launchers passed Git Bash syntax checks. No VSC data, checkpoint, or job was accessed; no training was initiated, and no existing research checkpoint was modified.
- The working branch is `improving`. Preserve the two pre-existing user edits to `evaluate-vsc39425-seed2-continuation.slurm` and `run-vsc39425-seed2-continuation.sh`; they are unrelated and must not be staged or reverted.

## Branch guidance

Work exclusively on `improving`. Pull from `origin improving` before work. Do not push to `main` or force-push.
