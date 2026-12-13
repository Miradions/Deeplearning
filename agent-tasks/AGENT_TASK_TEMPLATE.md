# AGENT_TASK_TEMPLATE.md — implement → validate → submit → hand off → stop

> **Session entry:** Read `agent-tasks/RESEARCH_GOAL.md` → `agent-tasks/handoffs/LIVE_STATE.MD` → most recent relevant handoff / journal entry. Then select the highest-priority **unblocked** action from `LIVE_STATE.MD` and inspect only necessary code. This is a task template, not a command to automatically run every planned experiment.

## Task specification (fill before work)

- **Selected task:** `<one concrete action from LIVE_STATE.MD>`
- **Research milestone:** `<link to RESEARCH_GOAL.md milestone>`
- **Hypothesis / completion criterion:** `<measurable, predeclared>`
- **Branch:** `learning` (verify; older `AGENTS.md` branch advice refers to `lito`)
- **Relevant source/config:** `<actual paths after inspection>`
- **Experiment manifest:** `experiments/manifests/ppo-both-random.yaml` **only if relevant and confirmed present**
- **Submission entry:** `project-files/orchestration/submit.py` **only after inspecting its actual CLI/API**
- **Authorized to submit costly jobs?:** `<yes, explicit scope / no>`

## Working rules

1. Read goal + live state at start; if a documented fact is stale, verify and reconcile rather than blindly following it.
2. Check branch (`learning`), clean/dirty tree, Git revision, actual launchers and command-line options before modifying files.
3. Implement the smallest testable change; reuse current MuJoCo environment, PPO/BC code, VSC job configuration and evaluation logic.
4. Run relevant local tests and the actual submission dry-run if implemented. Never pretend a test or dry-run passed.
5. Keep submitted experiments tied to a known Git commit and **immutable source/config snapshot**. Never edit a running job's code or evaluation set in place.
6. Check historical and current submission records (including `both-pipeline-jobs.txt` on VSC) before attempting any new submission. Avoid duplicate expensive runs.
7. If authorized, submit jobs once and capture *real* training/evaluation/collection IDs. **Submission accepted ≠ training succeeded.**
8. Do not poll `squeue` or `sacct` repeatedly, sleep, or keep an agent session open waiting for results. SLURM does the computation independently.
9. If VSC access is absent or job authorization is missing, deliver verified code/config/dry-run instructions and record `READY_NOT_SUBMITTED`; do not claim submission.
10. Do not push to `main`/`lito` or force-push. Commit to `learning` if requested/permitted; coordinate result commits instead of overwriting new changes.
11. Preserve scientific rules: final checkpoints, frozen normalizer, new independent test seeds, documented per-seed results, predeclared decisions.

## Execution checklist

- [ ] Read goal, live state, latest relevant handoff and journal finding.
- [ ] Confirm branch, status, upstream revision and relevant real file paths.
- [ ] Select a task that is not blocked by currently running experiments.
- [ ] Implement changes and run focused tests; validate manifest and launcher arguments.
- [ ] Check for existing job IDs/active or completed equivalent experiments.
- [ ] Record commit/config snapshot and submission parameters.
- [ ] If authorized, submit once; verify scheduler acknowledged actual job IDs (no training wait).
- [ ] Write a concrete handoff using `EXPERIMENT_HANDOFF_TEMPLATE.md` in `agent-tasks/handoffs/`.
- [ ] **Reconcile** `agent-tasks/handoffs/LIVE_STATE.MD`: update current task, implementation, jobs, blockers and next action; remove obsolete statements; don't append a session transcript.
- [ ] Append to `RESEARCH_JOURNAL.md` **only if new verified experimental findings/decisions exist**. Submission alone is not a scientific result.
- [ ] Commit handoff/state with source changes when appropriate, report facts and **stop**.

## Mandatory final response

**Task and implementation:** `<short summary + changed files>`  
**Branch / commit:** `learning / <actual SHA or unknown>`  
**Tests:** `<commands + pass/fail>`  
**Submission state:** `SUBMITTED | READY_NOT_SUBMITTED | FAILED_TO_SUBMIT | NO_SUBMISSION_REQUIRED`  
**Manifest and experiment ID:** `<actual values>`  
**SLURM job IDs:** `<actual IDs only>`  
**Output locations:** `<confirmed paths or unknown>`  
**Handoff:** `agent-tasks/handoffs/<actual name>.md`  
**Next independent task:** `<one actionable line from updated LIVE_STATE.MD>`  
**Blocked on:** `<facts only>`

**End session. No monitoring loop.**
