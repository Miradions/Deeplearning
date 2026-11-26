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
