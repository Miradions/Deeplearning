# Three-block exploratory extension: wording for the poster/report

## Short poster text

> **Exploratory three-block stacking.** A recurrent imitation policy trained on
> scripted demonstrations completed **91/100 stable three-block towers** on a
> fresh held-out set (95% Wilson CI: 83.8–95.2%). A matched 40-epoch checkpoint
> scored 74/100; 80 epochs improved the paired result (exact McNemar p=0.000221).
> This is one training seed with a fixed base and a controller that selects the
> next block/target, resets memory between placements, and performs the final
> withdrawal. The neural policy learns grasping, lifting, transport, placement
> and release. Success includes one further second of tower stability.
> Further seed replication and autonomous task sequencing remain future work.

## What is learned, and what is controlled?

The **91% is the result of the neural policy plus its task controller**. The
network chooses the four movement/gripper actions during each placement; no
scripted-expert actions are supplied at deployment. The controller provides
the active cube/target pair in the observation, detects first-placement success,
switches to the next pair and resets GRU memory. It then executes the fixed
open-gripper withdrawal after the second placement. Physics and the arm are
preserved through the switch; no block or robot is teleported. Inverse kinematics
is provided by the simulator, just as in the original experiments.

The policy sees one selected cube/target pair rather than the whole set of
blocks. **It cannot currently select the next block without the controller.**
Controller-free planning was not trained or tested. That would require full-scene
observations and continuous full-tower training, including sequence transitions
and withdrawal without external memory resets.

Suggested spoken sentence:

> “We achieved learned three-block manipulation with task-selection assistance:
> the neural network grasps and places the blocks, while a task controller selects
> the next block/target and performs final withdrawal.”

## Why training was fast

This was a **new recurrent behaviour-cloning model**, not a fast continuation
of the historical PPO weights. It reused the validated simulator, expert,
observation interface, inverse kinematics and success detector. Supervised
training repeatedly reused recorded expert examples instead of collecting
millions of new trial-and-error PPO interactions. GRU memory and demonstrations
of both placement heights were included, and new normalization was fitted only
on training episodes. Their individual causal contributions were not isolated.

The successful clean 40-versus-80-epoch comparison took **337.7 seconds locally**,
including fitting and evaluation but excluding expert-data collection. The
separate failed correction pilot took 674.8 seconds. These timings do not imply
that the new method solves a harder task at an equal budget to historical PPO;
training methods, data and objectives differ.

## Report amendment paragraph

After the original two-block study, we tested sequential reuse of the three
frozen PPO policies on 30 randomized contexts per seed. All completed the first
placement, but no full tower succeeded (0/90 descriptive seed-episodes). We
then trained a separate recurrent behaviour-cloning policy from demonstrations
of both placement heights. A GRU with 128 hidden units consumed the same
51-dimensional observation; xyz actions used squared-error supervision and the
gripper used binary cross-entropy. An auxiliary expert-phase classifier was used
only during training. Fresh normalization moments were fitted on training
episodes and frozen. Of 400 expert rollouts, 363 completed both placements;
whole tower episodes were split 80/20 before fitting.

An initial per-step mixed-control DAgger extension reduced 29/40 development
success to 0/40 and ended at 0/100 on its reserved test; we preserve that negative
finding. Based only on development evidence, a separate preregistered comparison
held architecture, data, normalization, initialization and optimizer trajectory
fixed while comparing 40 versus 80 supervised epochs. Both checkpoints were
saved and hashed before a fresh paired 100-context test. They scored 74/100 and
91/100, respectively (19 epoch-80-only and 2 epoch-40-only successes; exact
two-sided McNemar p=0.000221). Every success included both placements and 50
additional stable withdrawal steps. The 80-epoch model's nine failures comprised
two first-placement and seven second-placement timeouts.

The extension demonstrates learned three-block stacking under explicit pair
selection, memory resets and controller-driven final withdrawal, with a static
blue base and randomized starts for all cubes. The 91% measures this assisted
system. The neural network executes grasping, lifting, transport, placement and
release but does not independently select the next cube. It does
not establish autonomy in selecting blocks, robustness across training seeds,
five-block stacking, real-robot transfer or a causal benefit of memory alone.
Its percentages should not be treated as an equal-budget controlled comparison
against historical PPO results on different contexts. This experiment was
started after the outage and is labelled exploratory; the TA's allowance for
delayed original final scores is not assumed to be blanket approval of new work.

## Presentation artifacts

- Final revised A1 poster: `last_files/Poster_Block_Stacking_revised.pptx`; print-ready PDF alongside it. Main focus is two-block stacking with explicit randomized ranges; three-block work is a smaller extension. Assets and validation: `results/poster-revision-20261215/`.
- Two-block pick/carry/stack screenshot sequence: `results/robot-pick-transfer-stack-20261215/pick_carry_stack_sequence.png` (also SVG/PDF). Three genuine simulator frames from a successful original PPO-from-BC seed-1 rollout; model/pose/frame provenance and individual screenshots are alongside it. Use this to illustrate the original task, separately from the recurrent three-block extension.
- Updated Word report: `last_files/DeepLearning_ProjectReport_revised.docx` (Section VII).
- Figure: `results/three-cube-bc-epochs-seed0/heldout-success.svg` (vector) or `.png`.
- Video: `results/videos-three-cube-recurrent-20261215/gru80_three_cube_development.mp4`.
- Still frame: `results/videos-three-cube-recurrent-20261215/three_cube_final.png`.
- Quantitative evidence: `results/three-cube-bc-epochs-seed0/summary.json` and paired records.
- Protocol: `docs/three-cube-bc-epochs.md`; failed pilot: `docs/three-cube-recurrent-pilot.md`.
