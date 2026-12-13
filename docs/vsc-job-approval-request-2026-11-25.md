# VSC job approval request — both-random follow-up

**Status: conditional request prepared; do not submit yet.** This request is actionable
only after the owner verifies through SLURM accounting and available VSC files that the
planned work has not already been submitted/run, and verifies that the reserved v2 test
set has not already been used. The November 25 search found no matching logs in searched
result directories and no `both-pipeline-jobs.txt`; those absences do not establish that
the jobs were never submitted. SLURM accounting is pending.

## Proposed jobs

All jobs use cluster `wice`, partition `batch`, account
`lp_deeplearning_gt_2026b`. Training jobs request one node, one task, four CPUs and three
hours; the evaluation requests one task, one CPU and two hours. SLURM output/error files
and run artifacts are as specified below. The orchestration script submits the test with
`afterok` dependencies on both training branches.

| Branch | Array / source | Budget and settings | Expected records |
|---|---|---|---|
| A — continuation | Seeds 0,2; source PPO array job `62745595` | 2,048,000 extra timesteps per seed; resumes final model, normalizer and optimizer state, with no imitation loss or warm-up | `ppo-continue-JOB_SEED.out/.err`, new run with model, normalizer, config, metadata, summary/evaluation/progress records |
| B — gradual hand-over | Seeds 0–2; source BC array job `62745594` | 3,072,000 timesteps per seed; 100 critic-only rollouts, actor learning-rate ramp over 100 rollouts, initial std 0.3, BC coefficient 1.0/decay 0.99/batch 256 | `ppo-gradual-JOB_SEED.out/.err`, new run with model, normalizer, config, metadata, summary/evaluation/progress records |
| Paired v2 evaluation | Original seeds 0/1/2 (PPO job `62745595`), all gradual seeds, continued seeds 0/2 | Eight final policies on the same 200 starts | `final-test-both2-JOB.out/.err`, `results/final-test-both-v2-JOB/` with per-run results and summary |

The training environment loads PyTorch-bundle 2.1.2, Mesa 23.1.4 and the project `.venv-aloha`,
uses MuJoCo OSMesa, and limits BLAS/OpenMP to one thread. Continuation first reproduces
the source final development evaluation; gradual training first reproduces its BC
student. Source artifacts and logs must be present and validated before submission.

## Checks required before approval

1. Query VSC `sacct` (and, if relevant, `squeue`) for the expected source jobs and any
   continuation, gradual, or final-test jobs; determine IDs, states, exit codes and
   timestamps. Search all accessible project, results, logs and manifests. Record the
   outcome, including inconclusive accounting, without treating missing logs as proof.
2. Determine whether `stack_test_both_v2.json` was ever evaluated or otherwise exposed.
   Inspect archived results/logs, accounting job records, and available command outputs.
   If prior use cannot be ruled out, do not call it untouched or use it for a locked
   comparison; obtain owner direction on a new test design and fresh seed instead.
3. Inspect the actual v2 records and evaluator handling. The JSON generator metadata says
   target jitter X ±0.04/Y ±0.10 m and a nine-value pose format, while its prose
   description incorrectly says fixed target/seven values. Reconcile this before use.
4. Verify run directories for BC job `62745594` and PPO job `62745595`, required source
   files, repository revision/config, and available storage. Check if any subset of A/B
   already completed; request approval only for genuinely unexecuted work.

## Decision rules already declared in the lab journal

- A supports “the original recipe was just slow” only if both continued seeds reach at
  least 80% on the valid untouched test.
- B counts as better only if at least two of three gradual seeds reach at least 80% and
  development success does not remain at 0% for more than two consecutive evaluations
  after hand-over.
- Keep A and B separate in reporting. The test is final-checkpoint-only, paired across
  all eight policies, and must not be run before the checks above.

**Approval requested later:** after the owner has the accounting and prior-use check,
approve only the remaining unexecuted A/B jobs and their dependent evaluation as a group.
This document is not authorization to submit jobs. Do not run `run-both-fixes.sh` or call
`evaluate-both-v2.slurm` while the checks are pending.
