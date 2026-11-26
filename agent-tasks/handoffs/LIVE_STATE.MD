# LIVE_STATE.MD — operational snapshot

> Reconcile this file when verified state changes. It is not a session log. Keep experimental evidence in `RESEARCH_JOURNAL.md` only after a run produces new verified results.

## Task status

**PREPARED, NOT SUBMITTED** — the predeclared seed-2 continuation completed and met both its development and held-out thresholds. The next planned work is a matched zero-yaw versus +/-45-degree yaw experiment while retaining both-cube position randomization. Its generated evaluation sets must be committed and pushed before submitting any jobs.

## Verified continuation result (2026-11-26)

- Branch is `improving`; repository work must remain on this branch.
- Continuation job `62901553` extended only seed 2 from PPO job `62884078` by 2,048,000 interactions, for 5,120,000 total.
- Its 50-pose development curve began at 0% at 3,123,200 total timesteps, first reached 80% (40/50) at 3,772,416, and ended at 96% (48/50) at 5,120,000. Recovery was gradual and nonmonotonic.
- Paired test job `62901554` scored 175/200 (87.5%, Wilson 95% CI 82.20–91.39%) versus 1/200 (0.5%, 0.09–2.78%) for the preserved baseline. Discordant pairs: 174 continuation-only, 0 baseline-only; exact McNemar p=`8.35238971903811e-53`.
- Both predeclared 80% criteria were met for this one continued seed. This is an **extended-training** result; it is not an equal-budget result and does not revise the prior three-seed, 3.072M-per-seed scores (98%, 82.5%, 0%). See journal J-008 and `docs/both-random-yaw-comparison.md`.
- Source outputs and archive are committed: `ppo-continue-new-62901553_2.out`, `test-both-s2-continue-62901554.out`, and `results/final-test-both-vsc39425-seed2-continuation-62901554/`.

## Next experiment

- Protocol: `docs/both-random-yaw-comparison.md`; journal decision J-009.
- Matched arms: same both-cube position ranges, shaped reward, data sizes, BC/PPO settings and 5.12M total PPO steps per seed; movable yaw uniform +/-45 degrees versus fixed zero yaw. Three seeds per arm. Final checkpoints compared on the same locked test set.
- Prepared launchers: `prepare-both-yaw-eval-sets.sh`, `run-both-yaw-comparison.sh`, `evaluate-expert-both-yaw.slurm`, `collect-demonstrations-both-yaw.slurm`, `train-ppo-both-yaw.slurm`, and `evaluate-final-test-both-yaw.slurm`.
- Fresh evaluation seeds: 20261201 yaw expert (100); 20261203 development (50); 20261204 locked test (200); 20261206 zero-yaw expert (100). Demonstration seeds: 20261202 yaw, 20261205 zero-yaw (600 each). Next unused seed: 20261207.
- Generate sets on VSC, validate with the included pose-set validator, commit/push all four JSONs on `improving`, then run the automated pipeline. The pipeline refuses uncommitted datasets and gates each collection on >=95/100 successful, placed expert validation episodes. No training/test jobs have been submitted for this comparison.
- Reward restructuring remains a distinct future experiment for sample efficiency and prevention of policy collapse; do not mix reward changes into the yaw comparison.

## Local execution state

- This Windows sandbox has no Python executable or `.venv-aloha`; Python tests and MuJoCo validation were not run locally. A separate host with the project environment should run the documented tests and shell syntax checks before job submission.
- Existing user edits may be present in other files; inspect `git status` before staging. Preserve all checkpoints and ignored run artifacts.

## Branch guidance

Work exclusively on `improving`. Pull from `origin improving` before work. Do not push to `main` or force-push.
