# RESEARCH_JOURNAL.md — concise incremental findings index

> Append **only verified new experimental findings or consequential engineering decisions**. Do not use this as a session transcript. Full pre-existing history remains in `docs/from-first-grasp-to-stable-stack-2026-11-17.md` and `AGENTS.md` (snapshot through 2026-11-20). This file is not a replacement for that historical journal.
>
> The following baseline entries are condensed from the supplied `AGENTS.md`; they are **reported historical results**, not new runs verified in this session.

## Baseline findings transferred from existing briefing

### J-001 — Pure PPO becomes unreliable as placement range grows

- **Evidence:** PPO curriculum lift → ±1 → ±2 → ±3 → ±4 cm; historical jobs 62724915, 62725490–92, 62725537–38, 62730753–54, 62732028/30, 62738758.
- **Finding:** initial grasping can exploit the gripper's mechanical centering. At ±4 cm this ceases to suffice; accuracy matters.
- **Decision implication:** do not treat success on small offsets as evidence of generalized precise grasping. Measure grasp-centering error separately.
- **Source:** `AGENTS.md` §8 and existing lab journal §§12–17, 20.

### J-002 — Standalone behaviour cloning was insufficient

- **Evidence:** demonstrations job 62740340; BC job 62740395; development results 1/50, 6/50, 6/50 across seeds.
- **Finding:** learned centering was accurate, but the policy lifted too soon and lost cubes during carry; expert behavior depends on phase memory and wait steps.
- **Decision implication:** BC remains useful as initialization, not a validated full-task replacement.
- **Source:** `AGENTS.md` §§4, 8; lab journal §§18–19.

### J-003 — PPO from imitation improves two-block performance

- **Evidence:** jobs 62741759 and final test 62742200, `stack_test_4cm_v1`.
- **Finding:** per-seed 72.5%, 95%, 96%; pooled 87.8% vs 76% for reported pure PPO baselines on ±4 cm evaluation.
- **Caveat:** methods differ in training procedures; comparisons should be characterized accurately.
- **Decision implication:** preserve PPO-from-imitation reference implementation while testing more stable alternatives.
- **Source:** `AGENTS.md` §8, lab journal §§21–22.

### J-004 — Wide fixed-target two-block task was nearly solved

- **Evidence:** pipeline jobs 62743130–33; final `stack_test_wide_v1` (200 poses × 3 trained seeds).
- **Finding:** PPO-from-imitation succeeded 99.5%, 99.5%, 98.5%, totaling **595/600 = 99.2%**; pure PPO zero-shot baselines on this wider distribution scored 28% and 38.5%.
- **Caveat:** fixed target; **not multi-block height optimization**. Wide method was trained on the wide distribution while pure PPO zero-shot baselines were not.
- **Decision implication:** use as a successful narrow-task benchmark, not the final research outcome.
- **Source:** `AGENTS.md` §8, lab journal §23.

### J-005 — Both-cubes-randomized learning remains unstable

- **Evidence:** demonstration 62745593, BC 62745594, PPO-from-imitation 62745595, test 62745596 (`stack_test_both_v1`).
- **Finding:** seed success 0%, 99%, 5.5% after 3,072,000 steps per seed. Failed the predeclared ≥2/3 seeds ≥80% criterion.
- **Diagnosis:** after critic-only warmup, success can collapse; inaccurate critic and grasp–lift–hold behavior appear central. Not proven to be fixed by SAC or by longer training.
- **Decision implication:** prioritize controlled actor/critic stabilization and robust multi-seed comparisons.
- **Source:** `AGENTS.md` §§8–9, lab journal §24.

### J-006 — Follow-up runs were prepared; outcome unverified

- **Planned A:** continue both-random seeds 0 and 2 for 2,048,000 additional steps.
- **Planned B:** 100 critic-only rollouts and gradual actor LR ramp across 100 rollouts, 3,072,000 steps.
- **Planned evaluation:** `stack_test_both_v2`, seed 20261196. Historical script `run-both-fixes.sh` and `both-pipeline-jobs.txt`.
- **Status as of source cutoff:** **prepared or possibly submitted; actual job status/results unknown**.
- **Action:** inspect VSC registry/accounting and archive actual results before further claims or duplicate submissions.
- **Source:** `AGENTS.md` §9 and lab journal §25.

### J-007 — Fresh both-random gradual handover remained seed-sensitive

- **Date and evidence:** 2026-11-26; local copies of jobs 62884076–62884078 and successful final-test rerun 62901344; full source analysis in lab journal §27.
- **Question and criterion:** did 100 critic-only rollouts plus a 100-rollout actor learning-rate ramp produce reliable both-random stacking? Required at least 2/3 final-test seeds >=80% and no more than two consecutive zero-success development evaluations after handover.
- **Results:** on the fixed 200-pose seed-20261199 test, seeds 0/1/2 scored 196/200 (98%), 165/200 (82.5%), and 0/200. Two seeds met the test threshold, but all three violated the development stability condition. The successful archived evaluation is `results/final-test-both-vsc39425-62901344/`; job 62884079 failed to produce a test result.
- **Interpretation:** gradual handover did not prevent collapse or establish a causal improvement. This is one fresh training corpus and one held-out test; retain the failed seed and do not claim generalization beyond the tested distribution.
- **Decision:** preserve the predeclared one-seed-2 continuation question from lab journal §28. Its fresh paired test set (seed 20261200) is locked and committed at `fe1da8d`; VSC submission requires explicit approval and remote preflight.

### J-008 — Extended seed-2 continuation recovered on development and held-out test

- **Date and evidence:** 2026-11-26; pulled VSC outputs for continuation job 62901553 and paired final evaluation 62901554; test archive `results/final-test-both-vsc39425-seed2-continuation-62901554/`.
- **Predeclared question and criterion:** continue only seed 2 from job 62884078 by 2,048,000 further interactions and require at least 80% on both its fixed 50-pose development set and fresh 200-pose paired test. The test is seed 20261200, SHA-256 `f97915327a86b303ea3418350f43620518618d0219d17ab0e70903c461655c8a`.
- **Development curve:** initial evaluation was 0/50 at total timestep 3,123,200; first nonzero was 1/50 (2%) at 3,272,704; it reached 18/50 (36%) at 3,473,408. First crossed 80% at 40/50 at timestep 3,772,416, about 700k additional steps into continuation. The curve then fluctuated; final evaluation at 5,120,000 total steps was 48/50 (96%). Development criterion passed.
- **Paired held-out result:** preserved baseline 1/200 (0.5%; Wilson 95% interval 0.09–2.78%); continued checkpoint 175/200 (87.5%; 82.20–91.39%). On shared poses, 174 were continuation-only successes, zero baseline-only, and one success was shared; exact McNemar p = `8.35238971903811e-53`. Held-out criterion passed.
- **Interpretation:** both predeclared thresholds were met for this seed. This is a predeclared extended-training result, not an equal-budget result or a three-seed estimate. The earlier equal-budget three-seed run ended after 3.072M steps per seed with 98%, 82.5%, and 0% test rates; the additional 2.048M for seed 2 cannot be treated as an equal-budget comparison.
- **Decision:** prepare a matched yaw-randomization experiment with a fresh zero-yaw control. Both arms use BC then PPO from imitation, 5.12M total PPO steps per seed, identical reward and position ranges; only movable yaw training distribution differs. Keep reward restructuring as separate future work on sample efficiency and collapse. Protocol: `docs/both-random-yaw-comparison.md`.
- **Artifacts:** `both-vsc39425-seed2-continuation-jobs.txt`, `ppo-continue-new-62901553_2.out`, `test-both-s2-continue-62901554.out`, and the archive above.

### J-009 — Predeclared matched both-random yaw comparison (prepared, not submitted)

- **Date:** 2026-11-26.
- **Question:** does adding movable yaw +/-45 degrees to both-cube position randomization improve held-out stacking versus a matched zero-yaw control?
- **Design:** two arms, 600 expert episodes each; expert usability gate >=95/100 on independent validation sets and >=570/600 usable demonstrations; three BC and three PPO-from-BC seeds per arm; 5,120,000 PPO interactions per seed including 100 critic-only and 100 actor-ramp rollouts. Reward, geometry, position distributions and PPO settings are fixed.
- **Independent sets:** yaw expert seed 20261201 (100), yaw demonstrations seed 20261202 (600), development seed 20261203 (50), locked test seed 20261204 (200), zero-yaw demonstrations seed 20261205 (600), zero-yaw expert seed 20261206 (100). Evaluation sets must be generated, validated disjoint, committed and pushed before jobs.
- **Decision rule:** >=2/3 seeds per arm >=80% on final development and test; at least 2/3 per arm avoid >2 consecutive zero-success development evaluations after actor ramp. Claim consistent yaw-training gain only if all three seed-paired test differences favor yaw and pooled exact McNemar p<0.05. Final checkpoints only, same locked test, Wilson intervals and paired reporting.
- **Status:** configs, expert validation, pose-set validation, collection, PPO, paired evaluation and submission pipeline are prepared on `improving`; no spatial-randomization jobs were submitted in this turn. See `docs/both-random-yaw-comparison.md`.

### J-010 — Yaw randomization failed to improve both-random stacking

- **Date and evidence:** 2026-11-26; jobs 62909311-62909319 and committed outputs, including `results/final-test-both-yaw-62909319/yaw_comparison_summary.json`.
- **Question and predeclared criterion:** J-009 asked whether training with movable yaw +/-45 degrees improves final held-out success over a matched zero-yaw training arm; each arm needed >=2/3 seeds at >=80% development and test success, plus >=2/3 stable seeds. A consistent yaw gain additionally required all three paired seed differences to favor yaw and pooled exact McNemar p<0.05.
- **Gates:** expert validations were 100/100 for both yaw and zero-yaw (jobs 62909311/12). Collections yielded 588/600 yaw and 591/600 zero-yaw usable episodes (jobs 62909313/14), passing the 570-episode gates. All six BC and PPO seeds and paired final evaluation completed.
- **Locked test:** 200 shared poses, SHA-256 `70870576c35584c397af07e5d60b1bda6410b660660ba6881962712ed9cf7a6d`. Final test successes were yaw 0/200, 0/200, 0/200 and zero-yaw 46/200 (23.0%), 91/200 (45.5%), 35/200 (17.5%). Pooled yaw was 0/600 (0%, Wilson 95% CI 0-0.64%); zero-yaw was 172/600 (28.7%, 25.2-32.4%). Paired differences were -23.0, -45.5, and -17.5 percentage points; exact McNemar p-values were `2.842170943040401e-14`, `8.077935669463161e-28`, and `5.820766091346741e-11`. Pooled exact McNemar p=`3.3409558876152446e-52`.
- **Development and stability:** yaw final development scores were 0/50 for all seeds, with post-ramp longest zero-success streaks 89/95/61 evaluations. Zero-yaw final development scores were 5/50, 18/50, 12/50; streaks 16/15/25. No seed met the stability rule, and neither arm met either >=2/3 80% threshold.
- **Interpretation and decision:** the predeclared comparison provides no support for yaw randomization under this training recipe; all test comparisons favor the zero-yaw control, while both arms fail task viability and stability. Treat this as a negative result for the tested distributions, budgets and recipe; it does not establish why yaw training collapsed or rule out other methods. Keep reward redesign separate. Select and preregister the next experiment before another run.
- **Artifacts:** `both-yaw-comparison-jobs.txt`, expert/demo/BC/PPO/test logs for jobs 62909311-62909319, and `results/final-test-both-yaw-62909319/`.

### J-011 — Persistent imitation loss preserved demonstration actions but did not establish a stacking gain

- **Date and evidence:** 2026-11-28; training array job 62920696 (seeds 0/1/2), paired evaluation 62920697, logs `ppo-bc-retention-62920696_{0,1,2}.out` and `eval-ppo-bc-retention-62920697.out`, diagnostic archive `results/ppo-bc-retention-diagnostic-62920697/`.
- **Predeclared question and intervention:** `docs/ppo-finetuning-retention-diagnostic.md` compared existing decaying-loss runs from job 62909318 (`bc_coef=1`, `bc_decay=.99`) against fresh matched runs from the exact same per-seed BC checkpoints (job 62909316), changing only `bc_decay` to 1.0. Both used 100 critic-only rollouts, 100-rollout actor LR ramp, std 0.3, frozen BC normalizer, 5.12M interactions, same demos/seeds/PPO settings and zero-yaw both-cube position randomization. The 200-pose seed-20261207 set has SHA-256 `625ae494ac112b935036d735da23289d23ac72dd90a68a7951ebfe4f6b130080`; after job 62920697 it is a **used diagnostic set**, not an untouched test set.
- **Execution:** all three training tasks and evaluation completed. Each log reached 5,120,000 interactions; stderr files were empty; no traceback or training exception was found. Evaluation loaded all six final checkpoints and scored 200 episodes each. Warm-up `bc_mse=nan` entries are expected because the BC term is disabled before actor training (coefficient 0 and no BC minibatches); after warm-up all measured values were finite. The logs end with finite metrics and checkpoints were loadable by the evaluation job.
- **Initial / intermediate development signal:** the trainer's saved 50-pose development set includes randomized yaw although this experiment trains zero yaw. BC reproduction was exact, with initial successes 0/50, 1/50, 0/50 for seeds 0/1/2. Each run logged 103 evaluations: at 49,152 steps success was 0%, 2%, 0%; peak development success was 14% at 2,199,552, 30% at 4,599,808, and 10% at 4,399,104; final 5.12M scores were 8/50, 12/50, 6/50. These are not a zero-yaw initial-to-final comparison and are not held-out test evidence; the low development rates were present from the earliest evaluation, so they do not locate a deterioration onset. Training rollout success at 5.12M was 92%, 98%, 93%. Final explained variance was 0.962, 0.879, 0.915; approx KL 0.0251, 0.0266, 0.0196; entropy loss -0.711, -1.03, -0.777; value loss 21.4, 6.92, 16.9. Final actor LR scale was 1 and learning rate 0.0003. Constant-loss final logged BC MSE was 0.0147, 0.0135, 0.0139; mean of the final ten rollout MSE values was 0.01513, 0.01400, 0.01422. Across the same ten rollouts, decay controls averaged 2.505, 2.583, 1.846, so persistent loss reduced action MSE by 99.40%, 99.46%, 99.23%, respectively. This passes the predeclared action-MSE criterion for all three seeds. The coefficient was zero during warm-up then 1 throughout the persistent arm; actor LR ramped from zero to full after critic warm-up. No causal interpretation of a development-score deterioration is warranted because that development set contains yaw outside this experiment's zero-yaw distribution.
- **Final paired diagnostic evaluation:** decaying controls scored 198/200 (99.0%), 200/200 (100%), 192/200 (96.0%); persistent-loss models scored 199/200 (99.5%), 199/200 (99.5%), 198/200 (99.0%). Differences were +0.5, -0.5, +3.0 percentage points. On identical poses, persistent-only versus decay-only discordant outcomes were 2:1, 0:1, and 8:2 by seed (persistent wins:decay wins). Thus not all three paired differences favored persistent loss; pooled discordants were 10:4, exact two-sided McNemar p=0.1796. The predeclared success criterion failed despite a pooled rate of 596/600 (99.3%) versus 590/600 (98.3%). Per-seed Wilson 95% intervals are in `summary.json`. This is diagnostic evidence on a previously used set, not a fresh untouched-test estimate.
- **Failure mechanism:** decay had 10 failures total (2/200, 0/200, 8/200); persistent had 4 (1/200, 1/200, 2/200). Using maximum reward stage, decay failures ended at stage 3 (5; on target but did not complete stability/success), stage 2 (3; lifted but not on target), and stage 1 (2; grasped but not lifted clear). Persistent failures ended at stage 3 (2) or stage 2 (2); none at stage 1. Episode JSONs show 300-step timeouts and no explicit failure labels. Stages locate where progress stopped but do not identify exact release, tilt, contact, or stability causes. The evidence does not show a broad grasp–lift–hold regression; most failures reached target placement/stability, and final held-out success was high in both arms.
- **Interpretation / decision:** the first preregistered criterion passed, the second failed. Conclude that persistent loss maintained closer teacher actions on demonstration observations but did not establish a consistent or statistically significant stacking-success gain. Do not adopt it as a demonstrated task-success fix; keep it as an action-fidelity result. The BC checkpoints were not evaluated on this locked set, so initial BC capability on the test poses and actual retention versus forgetting are not measured. The 50-pose yaw-randomized development scores cannot fill that gap.
- **Next action:** no further training now. The original BC comparison is prepared but not yet run because VSC run artifacts are not available in this local checkout. Exact seed-to-checkpoint mapping (normalizer is `vecnormalize.pkl` in each same run directory): seed 0 `runs/bc_seed0_20261126T120129026727Z/final_model.zip`; seed 1 `runs/bc_seed1_20261126T120132142230Z/final_model.zip`; seed 2 `runs/bc_seed2_20261126T120129070569Z/final_model.zip`. The matched decay and persistent PPO outputs and all nine-policy postprocessor are in `evaluate-ppo-bc-retention-bc-diagnostic.slurm` and `project-files/scripts/summarize_policy_diagnostic.py`. On VSC, from the project root after pulling `improving`, submit exactly `sbatch evaluate-ppo-bc-retention-bc-diagnostic.slurm`. This runs deterministic policies with each run's frozen normalizer and the same poses/environment, writes exact paired tests plus Wilson intervals and phase/episode-stage metrics to `results/ppo-bc-retention-bc-diagnostic-<JOB>/`. Its output must be described only as a diagnostic on this reused set. Any new training comparison requires a separate preregistered question and new locked poses.
- **Artifacts:** job map `ppo-bc-retention-jobs.txt`; evaluation outputs and six per-run JSONs plus `summary.json` in `results/ppo-bc-retention-diagnostic-62920697/` (the result JSONs are not added by this documentation update).

### J-012 — PPO checkpoints substantially outperformed their BC initializations on a reused diagnostic set

- **Date and evidence:** 2026-11-30; evaluation job `62953591`, archived in `eval-ppo-bc-retention-bc-diagnostic-62953591.out` and `results/ppo-bc-retention-bc-diagnostic-62953591/`. The corresponding `.err` file is empty.
- **Question / design status:** this was the BC-baseline follow-up proposed in J-011, not a new training experiment. It evaluated the three original BC final checkpoints alongside their matched decaying-loss and persistent-loss PPO final checkpoints, using each run's frozen normalizer and 200 evaluation poses per policy. No new success decision threshold was predeclared for this follow-up.
- **Evaluation set:** seed 20261207, `stack_test_both_retention_v1`, SHA-256 `625ae494ac112b935036d735da23289d23ac72dd90a68a7951ebfe4f6b130080`. This set had already been used by evaluation job `62920697`; treat all results here as diagnostics, not untouched-test evidence.
- **Results by seed (BC / decay PPO / persistent-loss PPO):** seed 0: 91/200 (45.5%; Wilson 95% CI 38.75–52.42%) / 198/200 (99.0%; 96.43–99.73%) / 199/200 (99.5%; 97.22–99.91%); seed 1: 11/200 (5.5%; 3.10–9.58%) / 200/200 (100%; 98.12–100%) / 199/200 (99.5%; 97.22–99.91%); seed 2: 53/200 (26.5%; 20.87–33.02%) / 192/200 (96.0%; 92.31–97.96%) / 198/200 (99.0%; 96.43–99.73%). Pooled totals were 155/600 (25.8%) for BC, 590/600 (98.3%) for decay PPO, and 596/600 (99.3%) for persistent-loss PPO.
- **Matched BC-to-PPO comparisons:** decay PPO exceeded BC by 53.5, 94.5, and 69.5 percentage points for seeds 0/1/2; exact McNemar p-values were `4.789402585702178e-30`, `2.5489470578119236e-57`, and `1.846933796755538e-39`. Persistent-loss PPO exceeded BC by 54.0, 94.0, and 72.5 points; p-values were `1.7102257906158654e-31`, `5.0978941156238473e-57`, and `4.484155085839415e-44`. All three BC policies grasped all poses; of 445 BC failures, 371 stopped after lift-clear but before target placement, 69 reached placement but did not complete success/stability, and 5 grasped but did not lift clear.
- **Verification and interpretation:** all nine per-pose files contain 200 episodes; a local check confirmed each seed's three policies used identical ordered start poses and that discordant-pair counts reproduce `phase_metrics.json`. The archived summary and empty stderr confirm successful postprocessing, but no scheduler accounting was available locally. On this already-exposed diagnostic set, PPO fine-tuning checkpoints scored much higher than their BC initializations. This does not establish untouched generalization or isolate the causal effect of imitation-loss retention; it supplements but does not overturn J-011's failure to show a consistent persistent-loss gain over decay.
- **Decision:** close the BC baseline follow-up. Do not submit more VSC work without explicit approval. Any further evaluation claim requires a new preregistered comparison and fresh locked poses.
- **Artifacts:** `eval-ppo-bc-retention-bc-diagnostic-62953591.out`, `.err`, and all nine per-pose files plus `summary.json` and `phase_metrics.json` in `results/ppo-bc-retention-bc-diagnostic-62953591/`.

## Future entry template (copy only when evidence exists)

### J-NNN — Short research finding

- **Date and commit:** YYYY-MM-DD, SHA
- **Question and predeclared criterion:** ...
- **Experiment ID / manifest / job IDs:** ...
- **Environment and dataset:** ...; development or previously untouched final test
- **Results by seed:** ... including denominator and uncertainty as applicable
- **Interpretation and limitations:** ...
- **Decision and next research consequence:** ...
- **Artifacts:** `results/...`, VSC `runs/...` (do not invent paths)

**Update rule:** Do not repeat prior entries. Link to them and add only new outcomes or corrections with evidence. Rewrite `LIVE_STATE.MD` to reflect the current consequence; keep journal entries append-only. Preserve adverse results.
