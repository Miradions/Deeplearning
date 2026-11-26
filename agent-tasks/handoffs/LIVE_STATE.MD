# LIVE_STATE.MD — operational snapshot

> Reconcile this file when verified state changes. It is not a session log. Keep experimental evidence in `RESEARCH_JOURNAL.md` only after a run produces new verified results.

## Task status

**YAW COMPARISON COMPLETE; BOTH ARMS FAILED PREDECLARED VIABILITY.** Jobs 62909311-62909319 completed and are archived. See the latest-experiment summary below and J-010 in `RESEARCH_JOURNAL.md`.

## Verified continuation result (2026-11-26)

- Branch is `improving`; repository work must remain on this branch.
- Continuation job `62901553` extended only seed 2 from PPO job `62884078` by 2,048,000 interactions, for 5,120,000 total.
- Its 50-pose development curve began at 0% at 3,123,200 total timesteps, first reached 80% (40/50) at 3,772,416, and ended at 96% (48/50) at 5,120,000. Recovery was gradual and nonmonotonic.
- Paired test job `62901554` scored 175/200 (87.5%, Wilson 95% CI 82.20–91.39%) versus 1/200 (0.5%, 0.09–2.78%) for the preserved baseline. Discordant pairs: 174 continuation-only, 0 baseline-only; exact McNemar p=`8.35238971903811e-53`.
- Both predeclared 80% criteria were met for this one continued seed. This is an **extended-training** result; it is not an equal-budget result and does not revise the prior three-seed, 3.072M-per-seed scores (98%, 82.5%, 0%). See journal J-008 and `docs/both-random-yaw-comparison.md`.
- Source outputs and archive are committed: `ppo-continue-new-62901553_2.out`, `test-both-s2-continue-62901554.out`, and `results/final-test-both-vsc39425-seed2-continuation-62901554/`.

## Latest experiment: both-random yaw comparison

- Jobs 62909311/12 passed expert validation at 100/100 each; jobs 62909313/14 collected 588/600 yaw and 591/600 zero-yaw usable demonstrations, both above the 570 gate. Final paired test job 62909319 used test-set SHA-256 `70870576c35584c397af07e5d60b1bda6410b660660ba6881962712ed9cf7a6d`.
- On the shared 200-pose test, yaw seeds 0/1/2 scored 0/200 each; zero-yaw seeds scored 46/200, 91/200, and 35/200. Pooled: yaw 0/600 (0%; Wilson 95% CI 0-0.64%), zero-yaw 172/600 (28.7%; 25.2-32.4%). All three paired seed comparisons favored zero-yaw; pooled exact McNemar p=`3.3409558876152446e-52`.
- All yaw seeds ended at 0/50 development success and had longest post-ramp zero-success streaks of 89, 95, and 61 evaluations. Zero-yaw ended at 5/50, 18/50, and 12/50 with streaks 16, 15, and 25. No seed passed the stability rule; neither arm met the >=2/3 seed development/test threshold.
- Decision: the comparison does not support yaw randomization under this BC-to-PPO recipe. The retention diagnostic below reserves seed 20261207. Keep reward redesign separate; any further question needs its own preregistration. Next unused seed: 20261208. See J-010 in `RESEARCH_JOURNAL.md`.

## Next experiment: PPO behavior-retention diagnostic (prepared, not submitted)

- Protocol: `docs/ppo-finetuning-retention-diagnostic.md`. It compares the existing zero-yaw decaying-loss runs from job 62909318 with three matched runs using a constant BC coefficient (`bc_decay=1.0`) from the same BC checkpoints (job 62909316). All task, PPO, schedule, seed and demo settings are held fixed.
- The protocol was motivated by the committed yaw PPO logs: `bc_mse` rose from about 0.0042 to 0.008 within roughly 20 actor updates and later reached about 2.7 as the coefficient approached zero. This is behavioral drift evidence, not causal evidence.
- Fresh zero-yaw both-position-randomized test uses seed 20261207 (200 poses). Generate with `prepare-ppo-retention-eval-sets.sh`, validate with `project-files/scripts/validate_ppo_retention_eval.py`, commit/push the JSON, then run `run-ppo-bc-retention-diagnostic.sh`. No jobs have been submitted.
- Reward work remains separate. Do not expand randomization until the retention diagnostic has been completed and recorded.

## Local execution state

- This Windows sandbox has no Python executable or `.venv-aloha`; Python tests and MuJoCo validation were not run locally. A separate host with the project environment should run the documented tests and shell syntax checks before job submission.
- Existing user edits may be present in other files; inspect `git status` before staging. Preserve all checkpoints and ignored run artifacts. The current checkout also has local edits to `evaluate-vsc39425-seed2-continuation.slurm` and `run-vsc39425-seed2-continuation.sh`; these predate this result update and are unrelated to J-010.

## Branch guidance

Work exclusively on `improving`. Pull from `origin improving` before work. Do not push to `main` or force-push.
