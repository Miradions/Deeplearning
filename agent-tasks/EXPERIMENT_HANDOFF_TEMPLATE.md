# EXPERIMENT_HANDOFF_TEMPLATE.md — one submission / experiment

> Create a **new named file** in `agent-tasks/handoffs/` per actual submission, e.g. `2026-11-22-both-random-gradual.md`; never overwrite this template. `LIVE_STATE.MD` should link to the active handoff and summarize it in 1–2 lines rather than duplicating this report.

## Identity and research link

- **Research milestone:** `<RESEARCH_GOAL.md section>`
- **Task / hypothesis:** `<one sentence>`
- **Experiment ID:** `<actual>`
- **Manifest path:** `<actual>`
- **Branch / commit:** `learning / <actual SHA>`
- **Immutable source/config snapshot:** `<verified path or not implemented>`
- **Submission state:** `SUBMITTED | READY_NOT_SUBMITTED | FAILED_TO_SUBMIT`
- **Submission time (timezone):** `<actual>`

## Submitted SLURM jobs (actual IDs only)

| Stage | Job ID | Dependency | At handoff |
|---|---|---|---|
| Train / seed array | `not submitted` | — | `unknown/not submitted` |
| Evaluation | `not submitted` | `unknown` | `unknown/not submitted` |
| Collection / failure report | `not submitted` | `unknown` | `unknown/not submitted` |

## What was verified BEFORE submission

- **Code changes:** `<paths and purpose>`
- **Tests / dry-run:** `<commands and actual outcomes>`
- **Environment, config, seeds:** `<references, not a duplicated full config>`
- **Evaluation protocol:** `<dev vs final, frozen normalizer, final checkpoints>`
- **Artifact/log directory:** `<actual confirmed or unknown>`
- **Duplicate-submission check:** `<where and result>`

## What the next agent should do

1. **When appropriate, check actual final status:** `sacct -j ACTUAL_JOB_ID --format=JobID,State,ExitCode,Elapsed` (replace token with real ID; never paste angle-bracket placeholders into shell).
2. If still running: update state to **RUNNING** only if verified, and select a different unblocked task rather than waiting.
3. If completed: verify artifacts and evaluate deterministic final policies using frozen normalization; distinguish development and untouched final tests.
4. Append *new verified findings* to `agent-tasks/handoffs/RESEARCH_JOURNAL.md` and detailed existing lab journal as appropriate.
5. Reconcile `agent-tasks/handoffs/LIVE_STATE.MD` (replace obsolete status, update decision/next task). Do not treat exit code 0 alone as learned stacking success.

**Next independent task while SLURM runs:** `<one concrete task>`

## Blockers / unexpected behavior

`<facts only; if none, write none>`

**Handoff written and agent session ended; no polling loop.**
