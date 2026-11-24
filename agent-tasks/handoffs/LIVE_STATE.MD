# LIVE_STATE.MD — operational snapshot

> Reconcile this file when verified state changes. It is not a session log. Keep experimental evidence in `RESEARCH_JOURNAL.md` only after a run produces new verified results.

## Current objective

Advance from the existing two-block randomized-placement baseline toward reliable multi-block tower construction, as defined in `agent-tasks/RESEARCH_GOAL.md`.

## Verified local state (2026-11-22)

- Verified repository root is `C:/Users/Malep/Documents/ChatGPT/deeplearning/deeplearning`, remote is `https://github.com/miradions/deeplearning.git`, and current branch is `improving` tracking `origin/improving`.
- At verification, `HEAD` and `origin/improving` were both `2babef0` (`changes`) and the working tree was clean. This handoff refresh is now the only uncommitted change. No live VSC status or results have been verified.
- The start file's historical task assets exist on this branch: `project-files/orchestration/submit.py` and `experiments/manifests/ppo-both-random.yaml`.
- `submit.py` only exposes an `sbatch()` Python helper; it has no CLI, manifest reader, validation, dry-run, registry, or duplicate-submission protection.
- The manifest specifies only the gradual training launcher and evaluation launcher. It does not define the BC job/source argument required by `train-ppo-from-bc-gradual.slurm`, the continuation runs, or the dependency chain used by `run-both-fixes.sh`; it is not a complete runnable pipeline as written.
- Local `run-both-fixes.sh` records submissions in `both-pipeline-jobs.txt`, but that registry and VSC output logs/results are absent from this checkout.
- `ssh.exe` is available, but `sbatch`, `squeue`, and `sacct` are not installed locally. No remote VSC job status or historical submission has been verified.
- No job was submitted and no new experimental evidence was generated. The research journal remains unchanged.

## Evidence carried forward

- Historical both-cubes-random experiment: 0%, 99%, and 5.5% success across three seeds; not reliable by the predeclared criterion. Gradual-handover and continuation follow-ups were prepared, but their actual submission/results remain unknown.
- Historical follow-up details and methodology are in `AGENTS.md` and `RESEARCH_JOURNAL.md`; these are reported historical results, not independently rechecked in this session.

## Next actions

1. Obtain the actual VSC registry/accounting output for `run-both-fixes.sh` (job IDs, states, and results) before considering any repeat submission. This session could not verify VSC access or status.
2. Before using the manifest, repair or document its missing BC/source arguments and dependency chain; add explicit manifest validation and duplicate-submit protection to the orchestration entry point.
3. Do not submit expensive training from an unverified manifest or without confirmed job history and an explicitly authorized, verified submission path.
4. After VSC evidence arrives, record only verified outcomes in the journal, reconcile this snapshot, and select the next independent task toward multi-block stable-height optimization.

## Branch guidance

This checkout follows the user's explicit starting branch `improving`. The historical `AGENTS.md` names `lito` and the supplied operational snapshot named `learning`; neither was used as the checkout branch. Reconcile branch instructions with the user before any later branch change.
