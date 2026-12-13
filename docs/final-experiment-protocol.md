# From exploratory success to a reproducible final experiment

Status: planning draft, 17 November 2026. No final-protocol rerun is launched by
this document. The coach discussion was cancelled; its approval is not a dependency.

## Current work and next decision

- CPU continuation array **62738758** resumes the original-reward controls at
  ±4 cm, seeds 0 and 2, adding 2,048,000 transitions each. It retains four workers,
  entropy .01, 1 cm maximum EE increment, target KL .02 and the easy ready pose.
- A100 timing job **62738661** last showed pending with reason Priority. It is
  independent of the CPU learning runs; current remote status must be checked.
- Do not submit another learning trial until the continuation histories are read.

Assess final success on the original 50-pose validation set against the exact source
finals (72% and 92%). Read every validation checkpoint, not just the maximum, and
look for persistent improvement, plateau, collapse, missed grasps, tilt, offset
placements and timeouts. No new reward/control change is bundled into this test.
Treat this as the last budget extension alone before choosing the next route.

If both source paths improve consistently, define the next position distribution
before launching it. Prioritize expanding Y, then separately yaw and the original
robot ready pose. Declare budgets and selection rules. Do not interpret improvement
from two selected sources as reliable convergence across all training seeds.

If the weaker path stays stuck, freeze the best supported pure-PPO baseline and
evaluate a separately named demonstration-initialized method. Do not repeat an
unbounded succession of extra budgets or combine several proposed fixes.

## What the evidence currently supports

| Change or finding | Decision |
|---|---|
| Entropy .01 versus zero | Keep .01: zero worsened both tested final pairs |
| EE increment .01 versus .005 m | Keep .01: halving worsened both tested final pairs |
| Bounded flatness shaping | No consistent benefit over four continuation pairs; default stays zero |
| Initial quaternion normalization clipping | Not observed in the audited real checkpoints; no reset justified |
| Seed-2 orientation masking | Diagnostic sensitivity observed; not adopted as a controller fix |
| Off-center closing and saturation | Associated with failures; not proven sole causal mechanism |
| Four versus sixteen workers | About 2× faster complete PPO in a fixed-workload timing benchmark; learning equivalence untested |
| GPU | Decision awaits the same-node benchmark; simulation remains on CPU |

The strong learned-policy result is small-region stacking using state observations,
four EE/gripper actions, internal IK and an easier initial gripper pose. Broader
positions, yaw and the original ready pose are still separate uncompleted challenges.

## Freeze a protocol before final reruns

Write complete resolved configuration files and a machine-readable stage manifest.
Every stage must declare: task, start pose, spawn half-ranges/yaw, reward, action
mapping, PPO/normalization settings, transition budget, validation set/hash, source
checkpoint rule and transfer/resume behavior. Record code revision, source-policy
and normalizer hashes, actual transitions and SLURM resources. Stage ordering and
budgets must be the same for every declared seed, including unsuccessful ones.

Use **seeds 0, 1 and 2** for the full protocol from scratch. Earlier failed seed 1
stays in the exploratory ledger. Reusing selected source 0/2 checkpoints for final
reruns would condition results on earlier selection and is not an independent
three-seed test of the complete algorithm.

Default scientific configuration stays four CPU workers unless a separately
declared learning-quality check supports switching to sixteen. Matching aggregate
rollout size changes per-environment rollout length and GAE boundaries. Faster
hardware is not a fix for failure to learn. No H100 request is justified by hardware
prestige alone. Check credits and whole-job cost, not just transitions/second.

## Proposed minimal comparison matrix — budget not yet locked

This is a concrete starting proposal for the remaining comparisons, not permission
to launch 18M new transitions immediately. Revise once current results and credit
availability are known; then lock the protocol before reruns.

All methods share the same terminal stack geometry, easy initial hand pose, action
mapping, success thresholds, 300-step stack horizon and ±4 cm XY, zero-yaw task.
This isolates the current achievable task from later broad-generalization extensions.

| Method | Budget per complete seed | Purpose |
|---|---|---|
| Direct PPO, shaped reward | 2,048,000 stack transitions | Shared baseline |
| Curriculum PPO, shaped reward | 512,000 lift + 1,536,000 stack | Direct-versus-curriculum comparison at equal total interactions |
| Direct PPO, sparse reward | 2,048,000 stack transitions | Sparse-versus-shaped comparison, all other settings matched |

Three methods × three seeds × 2,048,000 gives **18,432,000 new interactions**.
The curriculum lift start distribution and stage-specific validation set must be
explicitly fixed in the manifest. Use final lift checkpoint for transfer, regardless
of its score, unless another rule is predeclared for every seed. The stack training
distribution and all non-curriculum stack settings must match direct training.
Do not use an earlier selected exploratory policy as a warm start for only one method.

Keep all unsuccessful outcomes, including sparse failures. Entropy, movement-step
and flatness comparisons are additional evidence, not substitutes for these planned
course comparisons. No repeated seed/control copy counts as another independent seed.

## Independent evaluation and reported metrics

Use a fixed development validation set for callbacks/selection. Name and label best
validation scores explicitly; the primary protocol comparison uses final policies.
After choosing the final protocol, reserve a new independently generated test set
with declared distributions and sample size. Evaluate every method/seed on identical
test poses. Do not use the test to choose reward weights, stages or checkpoints.

The previous `flatness_final_200_v1` set was held out for its declared experiment.
Now that its results have been examined, it cannot be the untouched final test for
new continuation, curriculum or demonstration decisions. Preserve its results as
that specific experiment's final comparison; do not relabel them as training data.

Report per-seed success and per-pose paired outcomes; mean/variation across complete
independent training seeds; episode lengths conditional on success; failure patterns;
total interactions including curriculum; simulator/optimizer/job wall times; and
actual resource use. Test-pose uncertainty and training-seed variation are distinct.
Do not compare raw returns across reward functions as equivalent task performance.

Broad evaluation separately measures ±5 cm X, ±10 cm Y and ±.785 rad yaw. Add
position-only and rotation-only diagnostics and separately evaluate the original
ready pose `(0.14, .50, .18)` m. An easy-start ±4 cm result must be labeled as such.

## Demonstration-assisted route if chosen

Validate the scripted expert on the declared demonstration distribution, collect
only training demonstrations, behavior-clone a policy, evaluate imitation alone,
then fine-tune with PPO. Separate demonstration and evaluation poses and disclose
privileged simulator-state access and the scripted controller. Report demonstration
collection interactions, examples, compute and PPO fine-tuning budget. If compared
against pure PPO, account for demonstration acquisition and avoid claiming equal
sample efficiency from PPO steps alone. The expert's success does not guarantee
imitation generalization. Keep the pure-PPO baseline and negative findings intact.

## Evidence and delivery work that does not depend on more learning

1. Consolidate entropy/precision histories, all eight flatness branch histories,
   final per-pose outputs, diagnostic reports, videos and source lineage.
2. Produce labeled learning curves, controlled-comparison tables and hardware plots.
3. Complete credit/resource accounting. Existing timing experiments do not establish
   actual credits consumed or CPU-only billing from a mixed allocation.
4. Update the journal and README with supported results and unresolved limitations.
5. Prepare the poster/report using original contributions, negative findings and
   method choices; preserve requirements concerning poster feedback and the report.

Do not spend the whole schedule on wider spawn regions while leaving the
reproducibility, equal-budget comparisons and written deliverables unfinished.
