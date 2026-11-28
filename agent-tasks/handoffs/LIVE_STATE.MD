# LIVE_STATE.MD — operational snapshot

> Reconcile this file when verified state changes. It is not a session log. Keep experimental evidence in `RESEARCH_JOURNAL.md` only after a run produces new verified results.

## Task status

**PPO–BC RETENTION DIAGNOSTIC COMPLETE.** Training job 62920696 and evaluation job 62920697 completed and are archived. Persistent imitation loss reduced demonstration-action MSE by about 99% for each seed, but the predeclared paired-success criterion failed. See J-011 in `RESEARCH_JOURNAL.md`.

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
- Decision: the comparison does not support yaw randomization under this BC-to-PPO recipe. The retention diagnostic below reserves seed 20261207. Keep reward redesign separate; any further question needs its own preregistration. Next unused seed: 20261208. See J-010 in `RESEARCH_JOURNAL.md`.

## Latest experiment: PPO behavior-retention diagnostic

- Protocol: `docs/ppo-finetuning-retention-diagnostic.md`; results and decision in J-011. Constant `bc_decay=1.0` versus matched `bc_decay=0.99`, jobs 62920696/62920697, test seed 20261207 (200 poses, SHA-256 `625ae494ac112b935036d735da23289d23ac72dd90a68a7951ebfe4f6b130080`).
- Execution completed for all three training seeds and all six final model evaluations. Final held-out rates: decay 99%, 100%, 96%; persistent 99.5%, 99.5%, 99%. Final-ten-rollout BC MSE fell by 99.40%, 99.46%, 99.23%; all seeds meet the action-MSE criterion. Paired success differences do not meet the preregistered criterion (seed 1 favors decay; pooled exact McNemar p=0.1796).
- Initial BC success logged on its 50-pose yaw-randomized development set was 0/50, 1/50, 0/50, so it cannot be compared directly with the zero-yaw locked test. Held-out per-episode diagnostics show remaining failures at stages 1–3; see J-011 for counts and limits.
- Decision: do not adopt persistent loss as an established stacking-success fix. No new training is planned. Recommended smallest follow-up: evaluate the original BC checkpoints on the already exposed 200-pose set as a diagnostic, then preregister any new training question with a fresh test set.

## Local execution state

- This Windows sandbox has no Python executable or `.venv-aloha`; Python tests and MuJoCo validation were not run locally. A separate host with the project environment should run the documented tests and shell syntax checks before job submission.
- Existing user edits may be present in other files; inspect `git status` before staging. Preserve all checkpoints and ignored run artifacts. The current checkout also has local edits to `evaluate-vsc39425-seed2-continuation.slurm` and `run-vsc39425-seed2-continuation.sh`; these predate this result update and are unrelated to J-011.

## Branch guidance

Work exclusively on `improving`. Pull from `origin improving` before work. Do not push to `main` or force-push.
