# Expert imitation baseline before PPO fine-tuning

This is a distinct method, not another pure-PPO continuation. Its first question is
whether a fresh policy trained to imitate successful scripted actions can stack
in closed loop on development poses. No demonstration-assisted performance has
been established yet. Do not combine BC with PPO before assessing imitation alone.

## Why this next experiment

The final original-reward continuations fell from 72%/92% to 70%/84% after another
2,048,000 interactions each. The full histories fluctuate: seed 0 peaks at 78%,
with a 69.6% last-ten mean; seed 2 peaks at 96%, with an 87.2% last-ten mean. This
does not establish statistically significant regression or that PPO can never improve,
but it does not support unbounded extra-budget extensions. The expert already
demonstrates feasibility. Imitation is a separately disclosed alternative to test,
not a guaranteed solution to broad generalization.

## Phase 1: collect independently sampled demonstrations

Submit once: `sbatch collect-demonstrations.slurm`.

- 200 independently sampled distinct poses, fixed generator seed **20261126**.
- Original two-cube stacking task; easy ready pinch `(0.20,0.50,0.08)` m.
- XY half-ranges **±4 cm**, zero yaw; original reward and detector.
- Sample poses are excluded from the already-used 50-pose development set and
  its nominal pose. This does not make development itself an untouched final test.
- Record raw `obs_t` (51 values) and expert `action_t` (four values) **before** stepping.
- Reset expert phase state every episode. Save episode IDs, poses, success, placement
  branch, steps, collection interactions, code/dataset hashes and versions.
- Expert phase labels are saved only for diagnosis. The student may not receive
  phase, phase timer, latched waypoint or any other extra state.
- Preserve every attempted episode and count every interaction. If any expert
  episode fails or uses the drop branch rather than verified placement, keep its
  evidence and stop before BC; do not silently discard it.
- Dataset output: `runs/demonstrations/stack4cm-JOB/`. No research policy is changed.

The collector's local engineering check produced 10/10 successful placed episodes
with 1,028 transitions. This checks the implementation, not VSC collection success
or learned-student performance. The actual 200-episode VSC corpus must pass its gate.

## Phase 2: train fresh supervised actors, then evaluate imitation alone

After collecting a successful corpus, submit:

```bash
sbatch train-bc.slurm runs/demonstrations/stack4cm-COLLECTION_JOB
```

One common demonstration corpus is shared by fresh policy seeds **0, 1 and 2**.
These measure initialization/optimization variation, not three independent expert
datasets. Split by episode using a fixed split seed, not by correlated individual
steps: 80% train, 20% held-out demonstration episodes. The complete independent
development pose set is reserved for closed-loop diagnostics.

Estimate fresh observation-normalization statistics from the **training episode
observations only**, then freeze them throughout fitting and evaluation. Do not
inherit the pure-PPO statistics. Fit the same 64×64 SB3 policy actor's raw action
means to bounded expert actions with supervised MSE. Use Adam learning rate .001,
batch 256 and **40 epochs**. Do not clip means inside the loss. Report held-out
episode MSE and per-action errors; a lower MSE is not itself successful stacking.

The actor still receives only the original 51 inputs and outputs the original four
actions. Critic and Gaussian log standard deviation are not learned by actor MSE;
they remain initialized and must not be described as a trained value/exploration
model. Deterministic evaluation uses the actor mean. No PPO updates, DAgger,
expert fallback or corrective teacher actions are allowed during these rollouts.

Save final actor policy plus matching frozen VecNormalize in ordinary run-compatible
files, along with config, dataset provenance, split membership, supervised history,
collection cost, update counts and closed-loop evaluation. PPO timestep counter zero
means no PPO interactions, not zero demonstration cost. BC epochs must not be
plotted as if they were PPO simulator transitions.

Primary initial outcome is the **final** 40-epoch actor's success on the reused
50-pose development set. This is not a new untouched test. Preserve failed seeds.
No large hyperparameter sweep or final-test selection is part of this first baseline.

## Interpretation and next gate

If imitation succeeds, inspect trajectories and determine a separately declared
BC-to-PPO protocol; account for demo collection and all fine-tuning interactions.
Compare against the preserved pure-PPO baseline without claiming equal sample
efficiency from PPO steps alone. A newly locked method needs a fresh final test.
Use the saved BC configuration for a future transfer: it records the explicit
`log_std_init: 0.0` policy setting required by the current compatibility check.
Initialize PPO from the actor as a new phase; do not resume its untrained critic
or treat the unused PPO optimizer in the saved archive as a BC optimizer state.

If action losses fall but closed-loop stacking fails, inspect covariate shift and
expert hidden-state ambiguity. The expert is stateful; similar observations can
have different target actions during waiting or phase transitions. A memoryless
MLP may average those targets. Increasing epochs alone may not fix that. Record
this outcome before adding memory, corrective demonstrations or extra observation
features, all of which would change the method.

Scope remains easy-start ±4 cm, zero-yaw. No evidence at this stage establishes
wide positions, rotation, original-start robustness or superiority over pure PPO.
