# LIVE_STATE.MD — current operational snapshot

> **Read this first after `RESEARCH_GOAL.md`.** This file is **not a chronological log**. Replace outdated facts, move experimental history to the journal, and retain only the current state, decisions, blockers and next executable actions. Do not append a new session transcript here.
>
> **Evidence cutoff:** project briefing supplied through **2026-11-20**, plus user-reported `learning` branch and initial orchestration files. **No live Git or VSC state has been checked for this snapshot.** All scheduler statuses are unknown until verified.

## 1. Current objective and next action

**Current objective:** Make the existing two-block randomized-placement task reliable across training seeds; concurrently establish a small, safe **submit-and-stop** experimental workflow on the `learning` branch.

**First action for the next agent:** Verify branch, worktree and exact contents/CLI of `project-files/orchestration/submit.py` and `experiments/manifests/ppo-both-random.yaml`; examine existing VSC PPO follow-up job records to avoid duplication. Then choose the highest-priority *unblocked* item in §5. Do not assume the submitted job or its results exist.

## 2. Operational context

| Item | Current information | Verification |
|---|---|---|
| Active development branch | `learning` (created from `lito`) | User-reported; verify with `git branch --show-current` |
| Git remote | `https://github.com/Miradions/Deeplearning` | Historical briefing; verify |
| Local checkout | `C:\Deeplearning` | Historical briefing; verify |
| Windows interpreter | `.venv-aloha\Scripts\python.exe` | Historical briefing; verify |
| VSC | `wice`, partition `batch`, account `lp_deeplearning_gt_2026b` | Historical briefing; verify permissions |
| VSC checkout | `$VSC_DATA/deep_learning/project` | Historical briefing; do not hardcode a user number |
| VSC environment | PyTorch-bundle 2.1.2, Mesa 23.1.4, Python 3.11, SB3 2.4.1 | Historical briefing; confirm per job |
| New orchestration | `project-files/orchestration/submit.py` | User reports added; API and tests not inspected |
| Experiment manifest | `experiments/manifests/ppo-both-random.yaml` | User reports added; contents not inspected |

On VSC: `cd "$VSC_DATA/deep_learning/project"` before using relative paths. SLURM jobs load the documented PyTorch and Mesa modules before `.venv-aloha`, with `MUJOCO_GL=osmesa` and `PYOPENGL_PLATFORM=osmesa`. Inspect the actual launcher to obtain complete settings.

**Historical `AGENTS.md` still says to work on `lito`. For this new work, the user explicitly chose `learning`; do not switch branches merely because the older briefing says otherwise.**

## 3. Implementation snapshot

| Capability | State | Relevant source |
|---|---|---|
| MuJoCo/Gym-ALOHA two-cube stacking + success detector | Implemented/tested historically | `project-files/environments/stacking_env.py` |
| Reward shaping, top-down IK and scripted expert | Implemented/tested historically | `rewards.py`, `kinematics.py`, `scripted_policy.py` in `project-files/environments/` |
| PPO, BC, PPO initialized from BC | Implemented and trained historically | `project-files/agents/` |
| Multiple-seed SLURM training and evaluation | Used historically | `run-wide-pipeline.sh`, `run-both-pipeline.sh`, `run-both-fixes.sh`, `*.slurm` (verify paths) |
| `submit.py` orchestration | Added according to user; **unverified** | `project-files/orchestration/submit.py` |
| Both-random manifest | Added according to user; **unverified** | `experiments/manifests/ppo-both-random.yaml` |
| Standalone SAC pipeline | Not established in supplied project evidence | Inspect before implementing |
| Multi-block height optimization / free rotation | Not implemented in supplied baseline | Future task |

Current baseline is **two blocks**, 51-state observation, 4 actions, 50 Hz, 300-step horizon; `ee` actions control XYZ and gripper, not orientation. Existing success requires released stable support for 0.2 s, not just being above the target.

## 4. Findings that affect the next decision

- Pure PPO vs PPO-from-imitation on ±4 cm held-out test: **76% vs 87.8%** pooled respectively; the compared methods had differing training procedures.
- PPO-from-imitation trained on a wide fixed-target distribution: **595/600 successful** (99.5%, 99.5%, 98.5% by seed).
- Both cubes randomized: **0%, 99%, 5.5%** by seed after 3,072,000 training steps each. **Not reliably solved.**
- A recurring PPO-from-imitation collapse after critic warm-up was diagnosed; actor/critic handover is a priority. Two follow-up approaches were prepared; outcomes not confirmed in available files.
- Fixed-target normalizers have poor behavior when target positions change. Do not assume zero-shot generalization to randomized target or block yaw.

Detailed evidence, job IDs and method caveats: `AGENTS.md` §§7–10 and existing `docs/from-first-grasp-to-stable-stack-2026-11-17.md`. Do not copy detailed trial logs into this snapshot.

## 5. Prioritized next tasks

| Priority | Task | State | Done when |
|---|---|---|---|
| P0 | Audit `submit.py` and both-random manifest; confirm branch and safe submit/dry-run interface | Needs verification | CLI/manifest validated, submission behavior understood, duplicate submission prevented |
| P0 | Check historical `run-both-fixes.sh` status and results before any repeat run | Unknown | Actual job IDs/states confirmed, results recorded if complete |
| P0 | Obtain reliable both-random two-block baseline; analyze actor/critic collapse | Open | Controlled multi-seed results and explicit decision documented |
| P1 | Add submit-once / handoff instructions and minimal tests (if missing) | Open | Agent can submit then stop with job IDs and next action |
| P1 | Implement and evaluate SAC / demonstration replay as justified comparison | Planned | Locally tested and reproducible, then evaluated on matched conditions |
| P2 | Block orientation control and randomized yaw | Planned | New control interface tested, held-out yaw evaluation |
| P2 | Multi-block scene, height metric and non-cubic blocks | Planned | Stable-height evaluation beyond the current two-block task |

**Selection rule:** If a required experiment is running, do not wait. Select the highest-priority independent unblocked coding/testing task, or finish with a concrete handoff if no such work is available. Do not submit expensive jobs without authorization.

## 6. SLURM status — verify before acting

No currently active SLURM job has been independently verified for this snapshot.

Historical follow-up script: `run-both-fixes.sh`; historical registry: `both-pipeline-jobs.txt` (look for `BOTH-FIXES GRADUAL=… CONTINUED=… TEST=…`). Check the real file and `sacct` for recorded job IDs. Do not re-run just because no jobs appear in `squeue`.

| Experiment | Job ID | State | Artifact / action |
|---|---|---|---|
| Both-random continuation + gradual-handover follow-up | Unverified | Unknown | Check `both-pipeline-jobs.txt` on VSC, then results and journal |
| New `learning`-branch manifest | None verified | No submission claim | Inspect `submit.py` before using |

When a new job is submitted, replace/add its concise record here: experiment ID, job IDs (train/eval/collect), submitted commit, manifest, expected artifact location, and **SUBMITTED**, not **SUCCEEDED**. Write the full submission details to a uniquely named handoff file.

## 7. Navigation and scientific safeguards

- Research objective: `agent-tasks/RESEARCH_GOAL.md`.
- Current state (this file): `agent-tasks/handoffs/LIVE_STATE.MD`.
- Research findings index: `agent-tasks/handoffs/RESEARCH_JOURNAL.md`; historical detailed journal: `docs/from-first-grasp-to-stable-stack-2026-11-17.md`.
- Task instructions: `agent-tasks/AGENT_TASK_TEMPLATE.md`; per-job handoff: `agent-tasks/EXPERIMENT_HANDOFF_TEMPLATE.md`.
- Training/eval: `project-files/agents/`; scene/reward/expert: `project-files/environments/`.
- Keep model archives and large `runs/` ignored; use results directories for compact report artifacts.
- Evaluate deterministic **final** checkpoints with frozen normalization. Do not call a reused final test untouched. Record new seeds and do not reuse those in `AGENTS.md` seed registry.
- Never edit a running job's code/config: use a committed revision and, ideally, immutable snapshot.
- `submit.py` must be inspected; do not invent its CLI flags, internal functions or ability to SSH.

## 8. Maintenance protocol (every agent session)

1. **Read** goal, live state, relevant handoff and necessary source files. Verify facts before acting.
2. **Reconcile, never append session logs:** replace superseded statuses, remove completed tasks from active queue, link important findings to the research journal/results.
3. **Keep it concise:** only facts that change the next task, what to avoid, or where to find evidence; no copies of config or long terminal logs.
4. **Verify job states:** submitted != running != finished != experimentally successful; `sacct` only when result status is relevant, no polling loop while training runs.
5. **One writer at a time:** reconcile concurrent commits; do not overwrite a newer `LIVE_STATE.MD`.
6. **Before ending:** update objective, work completed, blocker(s), any actual job IDs, exact next action, and changed Git revision if known. Preserve the existing journal as append-only evidence.

## 9. Last verified handoff

- Snapshot authored: 2026-11-22 from supplied briefing and user-reported branch/files; no Git/SLURM interrogation performed.
- Current code revision: **unknown**.
- New submissions: **none verified**.
- Next agent instruction: **Start with P0 audit/verification in §5, then implement or submit only what the checked code and permissions allow; write a submission handoff and stop without waiting.**
