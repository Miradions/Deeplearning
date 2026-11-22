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
