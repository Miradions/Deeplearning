# Preregistered proposal: position expansion and cube-yaw symmetry stress

**Status: development feasibility passed; locked evaluation pending.** The reserved
evaluation sets and checkpoint provenance are committed. Final model and normalizer files
remain on VSC and are not modified by this evaluation. This study evaluates the six final
policies from the 100- and 400-rollout actor-LR runs plus the scripted expert. It does not
retrain or select checkpoints.

## Evidence and question

The actor-ramp experiment finished under jobs 63025329/63025330. On the fresh locked
random-yaw set, the 100-ramp controls scored 190/200, 193/200, and 178/200 (561/600,
93.5%); 400-ramp treatments scored 194/200, 198/200, and 196/200 (588/600, 98%). The
400-ramp treatment improved final success, but the preregistered initial-collapse
reduction and faster-recovery criteria failed. Stability and final-retention criteria
passed. The combined adoption rule therefore remains **not supported**. The complete
verified outcome is in [`actor-lr-handover-comparison.md`](./actor-lr-handover-comparison.md).

Keep ramp-400 seed 1 (198/200, 99% on its previous locked test) as the current fallback;
its OOD robustness is unverified. Do not select or replace it using locked OOD results
before the full analysis is reviewed.

This next evaluation asks whether these final policies work beyond the position support
used for training, and whether their state representation handles square-cube yaw
symmetries. Position expansion is the primary capability question. Yaw beyond 45 degrees
is not assumed to be new physical geometry; its symmetry-equivalent representation stress
is reported separately.

## Reachable workspace and range audit

The training config uses movable-cube half-ranges X/Y = 5/10 cm around (0.20, 0.50) m,
target-cube half-ranges X/Y = 4/10 cm around (0.08, 0.50) m, and 10 cm minimum centre
separation. Proposed position expansion multiplies each of these four half-ranges by
1.5, keeping the centres and separation rule fixed:

| Object centre | Existing range (m) | Proposed 1.5x range (m) |
|---|---|---|
| Movable X | [0.150, 0.250] | **[0.125, 0.275]** |
| Movable Y | [0.400, 0.600] | **[0.350, 0.650]** |
| Target X | [0.040, 0.120] | **[0.020, 0.140]** |
| Target Y | [0.400, 0.600] | **[0.350, 0.650]** |

The configured commanded pinch box is X [0, 0.32], Y [0.32, 0.68], Z [0.018, 0.25] m.
All proposed cube centres (used as the grasp and place pinch targets) lie inside this
box, and the tabletop mesh bounds in world coordinates are approximately X
[-0.610, 0.610], Y [0.219, 0.981] m. A yaw-rotated square's axis-aligned footprint
half-extent is `0.02*(|cos(yaw)|+|sin(yaw)|)`, up to 2.83 cm; therefore a footprint near
the proposed low-X boundary can extend beyond the pinch-centre box. The implementation
checks the pinch target against the workspace and the full rotated footprint against the
table. It does not treat the pinch workspace as a collision-free cube-volume guarantee.
Exact joint reach and collisions remain physical feasibility questions.

Before generating or locking any OOD set, run the pinned MuJoCo/IK runtime over every
candidate pose and verify the grasp hover, cube-centre approach, and target approach are
reachable to 1 mm residual without joint-limit clipping or collision. Also run the
scripted expert on the development contexts. Do not remove individual hard poses after
seeing model outcomes. If the proposed bounds fail the predeclared IK screen, revise the
range design and commit that revision before any locked set is generated. A low expert
success rate is evidence that the tested range is not yet demonstrated feasible; it does
not by itself prove physical impossibility.

## Cube rotation symmetry and conditions

Both red and blue objects are exact cubes, whose full rigid-body rotational symmetry
group has 24 equivalent orientations. Under this task's upright-only reset randomization,
the relevant subgroup is the four 90-degree yaw rotations: the boxes have equal X and Y
sides, so yaw plus 90 degrees leaves their collision geometry unchanged. The unique
geometric yaw domain is therefore a 90-degree interval, represented canonically by
[-45, 45) degrees. Expanding a uniform yaw interval from +/-45 to +/-90 (or farther) adds
no new square-cube geometry. It does change the quaternion values supplied to the policy,
so it can test representation robustness, but it must not be described as new physical yaw
generalization.

Use four matched conditions, with one shared latent context ID per pose:

| Condition | Movable and target position scale | Movable yaw | Interpretation |
|---|---:|---|---|
| Reference | 1.0x | canonical `phi` in [-45, 45) | Existing training support |
| Position only | 1.5x | same `phi` | Primary new position support |
| Yaw symmetry only | 1.0x | `phi + sign*90°` | Quaternion/representation stress; same box geometry |
| Combined | 1.5x | `phi + sign*90°` | Expanded position plus representation stress |

For each context, sample normalized offsets for movable X/Y and target X/Y, a canonical
`phi`, and a balanced +/- yaw-shift sign once. Derive all four conditions from those same
latent draws. Reject a whole context (all conditions) if any condition violates the 10 cm
separation rule or the prelocked physical feasibility screen. Record the rejection rate;
this intentionally evaluates the common feasible support and must be described as such.
The shift sign is balanced so the representation stress includes both positive and
negative quarter-turn aliases. Preserve quaternion normalization/sign convention used by
the environment. Context IDs, not generated JSON array positions alone, define pairing.

The yaw-only condition is an explicit test of the question “does representing equivalent
square orientations outside the training quaternion range hurt these policies?” It is
not a separate claim that the physical cube has unseen orientations. If that distinction
is not useful to the project, report yaw-only and combined as symmetry-stress outcomes and
keep position-only as the physical OOD result.

## Evaluation sets and policies

Reserve fresh deterministic master-context seeds **20261214** (development, 100 contexts)
and **20261215** (locked test, 200 contexts). Generate four derived set files per split,
each containing the same context IDs across conditions. Development and locked context
IDs must be disjoint. Hash and commit every derived JSON before any evaluation. The
existing 20261212/13 sets and all earlier locked sets remain untouched and are not reused
as OOD outcomes.

Score all seven policies in every condition: final checkpoints for seeds 0/1/2 from the
100-rollout sustained-BC comparator and seeds 0/1/2 from the 400-rollout treatment, plus
the scripted expert. Use deterministic actions, each PPO run's frozen saved normalizer,
and the final checkpoint only. The expert has no normalizer. Development data may expose
feasibility or protocol bugs but cannot select a checkpoint. Evaluate the locked split
once after validation and never tune on it.

Counts: 7 policies x 4 conditions x (100 development + 200 locked contexts) = **8,400
episodes maximum**, or 2.52M environment steps at the 300-step cap. The locked portion is
5,600 episodes (1.68M maximum steps). Archive per-episode outcomes, context IDs, complete
9-value poses, terminal summaries, eval-set SHA-256, policy run paths, and analysis JSON.
Do not copy or rewrite model/checkpoint files.

## Preregistered analysis

Report per-policy-seed rates and Wilson 95% intervals, paired discordances, exact McNemar
tests, and context-cluster bootstrap intervals (10,000 resamples, fixed analysis seed)
for differences between each condition and its matched reference. Give equal weight to
the three training seeds; a 600-episode pooled rate is descriptive because seeds share
the same contexts. Correct the six seed-by-condition direct 400-vs-100 tests (three
matched model seeds in position-only and combined conditions) with Holm's method. Report
all results, including the expert and any failed feasibility gates.

1. **Physical/task feasibility gate:** all locked start and approach poses pass the IK
   screen. The expert must succeed on at least 90% of contexts in each position-only and
   combined condition. If this gate fails, retain the results but do not claim those
   conditions establish model generalization to a demonstrated feasible task.
2. **Position capability:** evaluate 100-ramp and 400-ramp families separately. A family
   supports the 1.5x position expansion only if, in both position-only and combined
   conditions, at least two of its three seeds reach >=80% success with a two-sided
   Wilson lower bound >=75%, and the equal-weight mean paired drop from matched reference
   is no worse than 10 percentage points. Also report the paired context-bootstrap 95%
   interval; it does not replace the per-seed rule.
3. **Yaw symmetry invariance:** separately for each family, at least two of three seeds
   must have the paired yaw-symmetry-only minus reference difference within +/-5
   percentage points, and the 90% context-bootstrap interval must lie within that same
   equivalence margin. Report the same check for combined versus position-only. Apply
   Holm adjustment across the six policy-seed yaw equivalence tests. A failure is
   representation sensitivity to an equivalent orientation, not a physical yaw failure.
4. **Schedule comparison:** report seed-matched 400-ramp versus 100-ramp differences in
   every condition with exact McNemar p-values and Holm-adjusted p-values across the six
   seed-by-condition tests for the two predeclared OOD contrasts. This is a comparison of
   the existing final policies, not
   evidence that either ramp caused a difference across all possible training seeds.

The capability objective is met only when the physical/task gate and position-capability
rule pass for at least one family. Report each family and condition independently; do not
change thresholds after opening the locked data.

## Compute, provenance, and validation

This is evaluation-only. Reuse the pinned VSC Python 3.11 / PyTorch 2.1.2 / SB3 2.4.1
runtime, `MUJOCO_GL=osmesa`, one-thread BLAS settings, clean `pip check`, and zero-skip
unittest gate. Extend the existing all-seed validator to check all six final model and
normalizer paths against the provenance records, validate config/normalizer settings,
verify all set hashes and context pairing, and refuse duplicate or missing context IDs.
Use the read-only SHA-256 collector for all six policy models/normalizers; do not load and
resave them. Verify output episode counts, pose/context alignment, deterministic replay,
paired-statistic recomputation, and summary-to-file hashes before committing the archive.

The earlier evaluation allocated 1 CPU, 8 GB, and 4 hours for 1,500 episodes. Linear
worst-case scaling to 8,400 episodes suggests about 22.4 hours. Reserve 1 CPU and 8 GB for
24 hours, or four condition batches with the same per-task cap and enough aggregate time;
confirm actual throughput on the 100-context development split before the locked run.
Evaluation is CPU-bound and needs no GPU. Reuse the existing final models, not their
training launcher. No training or job scheduling is authorized by this design.

## Improvement pathway if OOD capability fails

If the IK and expert gates pass but one or both policy families fail position expansion,
the next improvement should broaden both demonstrations and PPO training support. Before
training, preregister a 2x2 factorial: narrow versus 1.5x expert-demonstration coverage,
crossed with narrow versus 1.5x PPO environment randomization. Reuse a single stratified
expert corpus with a fixed episode-level split, ensuring the narrow subset is nested in
the broad set; oversample feasible boundary and long-transfer contexts. Fit a separate BC
initialization for each data-coverage arm, then train three seeds per cell with identical
architecture, reward, frozen-normalizer procedure, PPO budget, and sustained-BC schedule.
This separates whether coverage is limited by the initial imitation support, online PPO
experience, or their interaction. Add expert-driven aggregation (DAgger-style corrections)
only as a separately preregistered later factor, not mid-study.

The full factorial is 12 PPO runs x 5.12M = **61.44M environment steps**, plus six BC fits
and expanded expert collection. Retain the old six final models as fixed reference
policies, reserve new seeds and tests, and use only development data for any later choice
of ramp. If the expert gate fails at the proposed boundaries, improve and validate the
expert's reach/waypoint strategy or reduce the range before collecting the broad corpus;
do not label teacher failures as model generalization failures.

## Implementation and VSC procedure

Implementation is committed on `improving` (see the current live handoff for its commit).
The package is evaluation-only: [the OOD runner](../project-files/scripts/ood_generalization.py)
prepares and validates sets, scores the expert and six final policies, and computes the
predeclared analysis; [the input/archive validator](../project-files/scripts/validate_ood_generalization.py)
checks committed sets, all six SHA-256 identities, output completeness, and full episode
records. The unit suite includes a miniature real MuJoCo evaluation with initialized SB3
policy archives. It never calls PPO training.

Preparation uses reserved seeds 20261214 (100 development contexts) and 20261215 (200
locked contexts). It derives each condition from common normalized position/yaw draws,
balances positive and negative 90-degree aliases, rejects a context across all conditions
if any workspace/table/minimum-separation/IK screen fails, and preserves rejection counts.
The IK screen checks four top-down grasp/hover/place points at <=1 mm residual and rejects
solutions within 1e-5 rad of a joint limit; it does not simulate collision clearance. The scripted expert is
then evaluated on development. The locked launcher refuses to start unless the saved
development analysis passes the >=90% expert gate in both position-only and combined
conditions. No contexts are removed based on policy outcomes.

The locked retry uses a single manual pipeline command. Its CPU preflight job runs the
OOD regression fixture, Bash syntax checks, pinned runtime and dependency checks, full
zero-skip test gate, four-set hash validation, archived-development episode validation,
expert gate, and six-checkpoint provenance validation. The evaluation job is submitted
with `afterok`, repeats the relevant tests and input/provenance checks immediately before
evaluation, then validates and analyzes the locked archive. A failed gate prevents locked
episodes from starting. No GPU is requested because this workload is MuJoCo simulation and
statistical analysis; it uses the established 1 CPU/8 GB configuration and 24-hour cap.

On VSC, from `$VSC_DATA/deep_learning/project`:

```bash
cd "$VSC_DATA/deep_learning/project"
git pull --ff-only origin improving
bash run-ood-locked-pipeline.sh
# Use the two numeric IDs printed by the launcher.
PREFLIGHT_JOB=12345678
LOCKED_EVALUATION_JOB=12345679
sacct -j "$PREFLIGHT_JOB,$LOCKED_EVALUATION_JOB" --format=JobID,JobName%28,State,Elapsed,ExitCode
git pull --ff-only origin improving
git add "results/ood-generalization-locked-preflight-${PREFLIGHT_JOB}" \
  "results/ood-generalization-locked-runcheck-${LOCKED_EVALUATION_JOB}" \
  "results/ood-generalization-locked-${LOCKED_EVALUATION_JOB}"
git commit -m "Archive locked OOD generalization evaluation"
git push origin improving
```

The evaluator resolves final model and normalizer paths from the committed VSC provenance
snapshot, rehashes them against the recorded SHA-256 values, loads saved normalizers frozen,
uses deterministic actor means, and repeats one context per policy/condition to verify
determinism. Each episode stores the full nine-value initial pose, stage-step counts,
failure mechanism, and terminal release/support/robot-clearance/alignment/stability
predicates. The archive validator and analysis run automatically in each Slurm task.
Evaluation is limited to the exact final checkpoints in the provenance file; no best model
or checkpoint-selection path exists.

The analysis bootstrap seed is fixed at 20261216 (analysis-only, not a pose-set seed),
with 10,000 context-cluster resamples. It reports Wilson intervals, paired discordances
and exact McNemar tests, Holm-adjusted ramp and equivalence comparisons, stage and failure
counts, terminal predicates, and matched bootstrap intervals. The scientific thresholds
and decision rules above are unchanged.

The OOD development evaluation completed as VSC job 63038307. Archive validation passed,
and scripted-expert feasibility passed at 95% for position-only and 97% for combined.
Locked job 63043485 stopped at the development-analysis/pose-hash comparison before any
locked episode ran. The failure was caused by condition hashes being assigned after an
unconditional error branch, leaving successful validation reports with empty hash maps.
The correction collects and strictly validates all four raw condition-file hashes, and the
locked preflight revalidates the committed development archive and source pose files before
submission. No locked results exist from the failed job. Existing evaluation sets, models,
normalizers, criteria, and development archive are preserved. The next locked attempt uses
the automated two-job pipeline defined in `run-ood-locked-pipeline.sh`,
`preflight-ood-locked.slurm`, and `evaluate-ood-locked.slurm`; it does not regenerate any
evaluation sets or change the preregistered conditions.
