# Bounded local three-cube learning pilot

Declared 15 December 2026 before collecting new demonstrations or training.
The owner requests a preliminary result within 2–3 hours. The TA message permits
missing final scores caused by the outage to be added to the January 4 report;
this newly started extension is exploratory and is not assumed to qualify for
the same exception. The original two-cube study and measured 0/90 three-cube
transfer result remain valid regardless of this pilot's outcome.

## Question and scope

Can one newly trained recurrent imitation policy build three-cube towers with
the same pair-selection assistance and physical success criteria as the prior
diagnostic? Reuse the validated environment and expert, not their measured
success as a substitute for learned-policy performance. The blue base is fixed
within an episode and both other cubes are dynamic and present from the start.
Both placement targets and movable starts are randomized as before, including
yaw. No robot or cube is teleported between placements.

This changes architecture, training data and input statistics, so it is a new
method extension, not a single-factor or equal-budget comparison with PPO.
There is no claim of learning autonomous block selection. No original trained
PPO checkpoint or normalizer is overwritten or modified.

## Fast training recipe

- Collect 400 complete-scene scripted rollouts using fresh pose seed 20261218,
  with four CPU worker processes. Preserve all attempted outcomes; fit initial
  imitation only on episodes where both placements succeeded. Require >=75%
  successful collection and >=20 successful scenes. The separate final scoring
  also requires the one-second withdrawal check.
- Split whole successful tower episodes 80/20 using split-only RNG 20261224;
  both placements from one scene remain in the same split. Fit fresh input
  moments using only the training observations, covering both target heights.
  Freeze these moments for all later training/evaluation; clip inputs at 10.
  Do not patch the old two-cube normalizer or use evaluation observations.
- Model seed 0, 51 input values, one GRU layer with 128 hidden units. The output
  predicts three continuous action means and a binary gripper logit. An
  auxiliary head predicts the expert phase during training only. At inference,
  xyz is clipped to [-1,1] and the gripper uses the logit's sign. Memory resets
  at each new scene/placement, controlled by the declared sequencer.
- Initial 40 epochs, batches of 16 full placement sequences, Adam lr 0.001,
  gradient norm cap 1. Loss = xyz action MSE + 0.25 binary-gripper cross-entropy
  + 0.05 expert-phase cross-entropy, masked for padded sequence steps. The
  network receives neither the expert phase nor expert actions at deployment.
- Monitor the same 40 development contexts every ten epochs and at round end.
  If final development success is <80%, allow up to three DAgger correction
  rounds: 100 new contexts each using pose seeds 20261221/22/23, teacher action
  probabilities 0.5/0.25/0.1. The teacher labels visited states even when the
  student controls the arm; include failed student trajectories as corrections.
  Each round refits on accumulated data for 20 epochs at lr 0.0003, keeping
  original supervised validation episodes and input moments unchanged.
- Stop additional correction rounds when development success reaches >=80%,
  or the 90-minute training budget is reached. Finish the current epoch and
  save it. Save `latest_model.pt` every epoch and final model before test.
  This is development-based stopping, not locked-test checkpoint selection.

CPU benchmark on this PC: a synthetic GRU128 batch of 16 x 160 steps took
approximately 0.058 s per optimizer update with four threads (0.148 s with one).
This is an engineering benchmark, not a guarantee of total training time.
MuJoCo data collection and inference use CPU. No GPU package installation is
needed and no VSC access/submission is involved.

## Evaluation declared before training

Fresh development seed 20261219 (40 contexts) and locked test seed 20261220
(100 contexts) are generated and committed before training. The prior 30-scene
diagnostic is already exposed and is not reused as a fresh test. The locked
set is evaluated once after saving/hash-locking the final checkpoint, including
when development-based stopping is triggered. No extra training follows test
inspection in this pilot.

Full success requires both placements, the original support/alignment/tilt/
speed/release/robot-clearance criteria, and 50 further stable withdrawal steps.
Report full towers, first placement, conditional second placement, failures,
per-episode records and Wilson 95% intervals. >=80/100 is the declared
preliminary viability threshold; any nonzero number is a demonstration of
possibility under assistance, not proof of reliable generalization. This is
one training seed; never present it as a three-seed result or compare its
percentage directly to different historical pose sets as a controlled gain.

## Artifacts and launch

Implementation: `agents/three_cube_recurrent.py` and
`scripts/train_three_cube_recurrent.py`. Corpus, checkpoints and run metadata
stay under ignored `runs/`. Small metadata, loss history, development records
and final locked evaluation are saved under `results/`. Retain negative results.

```powershell
.venv-aloha\Scripts\python.exe -u project-files/scripts/train_three_cube_recurrent.py --output-dir runs/three-cube-recurrent-pilot-seed0 --results-dir results/three-cube-recurrent-pilot-seed0 --workers 4 --max-minutes 90
```

The final checkpoint includes network weights and its fitted normalizer; the
controller class restores both together. The standard historical PPO loader
must not be used for this new architecture. Existing policy archives remain
available for the completed baseline and diagnostics.

## Completed outcome (15 December 2026)

Collection produced 363/400 episodes with both placements successful. The
initial recurrent BC model reached 29/40 full development towers after 40 epochs.
The per-step mixed-control DAgger variant then collapsed to 0/40 after its first
correction round and remained there through rounds two and three. The final
checkpoint scored **0/100** on its preregistered locked test (Wilson 95% 0–3.70%).
None completed the first placement. The pipeline completed in 674.8 seconds.

Mixed-control collection succeeded on both placements in 39/100, 0/100 and
0/100 scenes in correction rounds 1/2/3 respectively. This is a negative result
for this particular recurrent learner / phase-machine teacher / per-step
mixing recipe, not evidence that DAgger generally cannot work. No sole causal
mechanism is established. Corpus hashes, loss history, all development scores,
final model hash and locked failures are retained in
`results/three-cube-recurrent-pilot-seed0/`. Models/corpora remain in `runs/`.

The independent clean-duration comparison was declared using only this pilot's
development evidence before its locked outcome informed any decision. See
`docs/three-cube-bc-epochs.md`; it preserves both clean checkpoints and uses a
different fresh test set. Do not select this pilot's final model for deployment.
