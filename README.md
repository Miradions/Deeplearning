# Robotic block stacking in MuJoCo

This completed KU Leuven deep-learning project trained a simulated ALOHA arm to pick up a 4 cm cube, stack it on a second cube, and withdraw its gripper while leaving the stack stable. We compared pure proximal policy optimization (PPO), behaviour cloning (BC) from a scripted expert, and PPO fine-tuned from BC. The learned policies stacked reliably on reference poses. Their success fell when tested on wider positions and physically equivalent cube orientations.

## Task and methods

[StackingEnv](project-files/environments/stacking_env.py) combines MuJoCo physics, the Gym-ALOHA ViperX robot, and a Gymnasium interface. The trained policies use a **51-value simulator-state observation** covering the arm and gripper, cube poses and velocities, relative positions, contacts, and differences between commanded and measured positions. They output **four continuous actions** in end-effector mode: three pinch-point displacement commands and one gripper command. The simulator handles inverse kinematics. Each episode lasts up to 300 control steps at 50 Hz.

A successful stack requires target support, release, clearance from the robot, alignment within 1.5 cm horizontally and 0.9 cm vertically, cube tilt within 5°, and low linear and angular velocity. These conditions must hold for 0.20 seconds. The [staged reward](project-files/environments/rewards.py) provides intermediate feedback for approaching, grasping, lifting, and placing the cube.

| Method | Implementation |
| --- | --- |
| Pure PPO | A [PPO agent](project-files/agents/train_ppo.py) learned through a lift-to-stack curriculum with progressively wider starting positions. |
| Behaviour cloning | A [scripted expert](project-files/environments/scripted_policy.py) approached, grasped, lifted, aligned, placed, released, and retreated. [BC](project-files/agents/train_bc.py) fitted a policy to its observation-action demonstrations. |
| PPO from BC | [Fine-tuning](project-files/agents/train_ppo_from_bc.py) started from the cloned actor with frozen observation normalization, a critic-only warm-up, an actor learning-rate ramp where configured, and an imitation loss. Controlled experiments varied retention of the imitation loss and the duration of the actor ramp. |

## Results across the project

Each result below belongs to its own pose distribution and evaluation protocol. The 200-pose locked comparisons used deterministic final checkpoints on matched poses within each study.

| Study | Finding | VSC evidence |
| --- | --- | --- |
| Fixed target, ±4 cm movable-cube offsets | PPO from BC scored **527/600 (87.8%)** across three seeds. Pure PPO scored **304/400 (76.0%)** across two seeds. | [Job 62742200](results/final-test-62742200/test_4cm_200/summary.json) |
| Fixed target, wider movable-cube offsets | After training for the wider distribution (X ±5 cm, Y ±10 cm), PPO from BC scored **595/600 (99.2%)** across three seeds. The earlier pure PPO checkpoints scored 28% and 38.5% when evaluated on those poses. | [Job 62743133](results/final-test-wide-62743133/summary.json) |
| Both cube positions randomized | The initial three-seed run scored **0%, 99%, and 5.5%**. The result fell short of the predefined requirement of at least two seeds reaching 80%. | [Job 62745596](results/final-test-both-62745596/summary.json) |
| Yaw-randomized training diagnostic | On 50 matched random-yaw poses per policy, yaw-trained BC scored **60%, 22%, and 52%**. The three corresponding PPO policies each scored **0%**. The expert scored **100%**. | [Job 63003283](results/yaw-failure-diagnostic-63003283/summary.json) · [Research journal, J-023](agent-tasks/handoffs/RESEARCH_JOURNAL.md) |
| Sustained imitation loss | Holding the BC coefficient constant yielded **99%, 96%, and 88%** versus **0% for each matched decay control**. Early training collapse persisted. | [Job 63006617](results/sustained-bc-locked-test-63006617/summary.json) · [Study analysis](docs/sustained-bc-comparison.md) |
| Actor learning-rate ramp | The 400-rollout ramp scored **588/600 (98.0%)** versus **561/600 (93.5%)** for the 100-rollout ramp. Late stability and final retention improved under the study's criteria. Initial collapse and faster recovery criteria were missed, so the joint adoption criterion was unmet. | [Job 63025330](results/actor-lr-ramp400-locked-test-63025330/summary.json) · [Study analysis](docs/actor-lr-handover-comparison.md) |

## Final locked generalization study

The last archived evaluation used **200 matched contexts per condition**. It varied the cube positions and the movable cube's orientation separately and together. The position-only condition expanded the planned position ranges by 1.5×, subject to a shared feasibility screen. The yaw-only condition kept positions fixed and applied equivalent quarter turns about the vertical axis. Each learned-policy column pools 600 outcomes across three training seeds. The scripted expert contributed 200 outcomes per condition.

| Locked condition | 100-rollout ramp | 400-rollout ramp | Scripted expert |
| --- | ---: | ---: | ---: |
| Reference positions and canonical yaw | 571/600 (95.2%) | 589/600 (98.2%) | 198/200 (99.0%) |
| Wider positions only | 514/600 (85.7%) | 547/600 (91.2%) | 190/200 (95.0%) |
| Quarter-turn yaw variants only | 357/600 (59.5%) | 446/600 (74.3%) | 198/200 (99.0%) |
| Wider positions and quarter-turn yaw variants | 288/600 (48.0%) | 392/600 (65.3%) | 191/200 (95.5%) |

Both ramp groups met the preregistered position-only criterion. Both missed yaw equivalence and the combined generalization criteria. The archived analysis includes per-seed scores, paired contrasts, uncertainty intervals, and terminal failure categories. [VSC job 63044005 analysis](results/ood-generalization-locked-63044005/analysis.json) · [Study protocol](docs/ood-generalization-expansion.md)

### What the yaw results mean

A quarter turn about the vertical axis preserves the cube's footprint. At matched positions, the expert scored 99.0% with both orientation representations, while the 400-rollout group dropped by **23.8 percentage points** based on the unrounded counts. The current observation uses a sign-normalized quaternion that gives distinct inputs to equivalent quarter turns. The experiment establishes sensitivity to the yaw variants. The role of the encoding, training distribution, and learned control strategy remains unresolved. [Observation code](project-files/environments/stacking_env.py) · [Locked analysis](results/ood-generalization-locked-63044005/analysis.json)

The most common failure category for the 400-rollout group in the combined condition was **lifted but not stably placed** (108 of 208 failures). In the earlier yaw diagnostic, 149 of 150 random-yaw episodes from the yaw-trained PPO policies ended without release, and 141 ended with robot contact. These diagnostics point to the lift-to-placement transition and release as places to investigate. They describe two different policy comparisons. [Locked OOD analysis](results/ood-generalization-locked-63044005/analysis.json) · [Yaw diagnostic, J-023](agent-tasks/handoffs/RESEARCH_JOURNAL.md)

## Exploratory three-block extension

A newly trained **recurrent behaviour-cloning policy** completed **91/100 stable
three-block towers** on a fresh held-out test (Wilson 95% CI: 83.8–95.2%). A matched
40-epoch checkpoint scored 74/100; the 80-epoch result improved the paired outcome
(exact McNemar p=0.000221). This is one model seed and a separate extension from
the historical PPO experiments. A per-step mixed-control correction pilot failed
at 0/100 and is retained in the records.

The neural policy learns movement and gripper actions for grasping, lifting,
carrying, placement and release. A task controller selects the active cube and
target, switches pairs, resets recurrent memory and performs the final withdrawal.
The blue base is fixed within an episode; both other cubes are dynamic and all
initial positions are randomized. Success requires both placements and one further
second of stability. **The 91% is assisted-system performance; controller-free
block selection and sequencing have not been trained or tested.**

The extension trained quickly by reusing the existing simulator/IK/expert and
learning from recorded trajectories, with memory and training data for both
placement heights. It did not repeat millions of PPO exploration steps or
continue the historical PPO weights. Only the 40-versus-80-epoch comparison
isolates a single training factor. [Protocol and results](docs/three-cube-bc-epochs.md)
· [Poster/report wording](docs/three-block-poster-amendment.md)
· [Actual neural-policy video](results/videos-three-cube-recurrent-20261215/gru80_three_cube_development.mp4)

## Conclusion and limitations

The original study demonstrated stable two-block stacking in simulation and measured where it breaks down. Learning from demonstrations improved fixed-target stacking, and sustained imitation supervision preserved more of the learned behaviour during fine-tuning. The final reference results were strong across seeds, while equivalent cube orientations and wider positions together remained the hardest evaluated condition. That multi-seed evidence covers state-based simulated control of one active arm and two cubes. The later recurrent-imitation extension demonstrates assisted three-block stacking for one model seed; autonomous sequencing and replication across seeds remain open.

For future research, the most direct comparison would test a cube-symmetry-aware orientation representation against the existing quaternion input. Matched successful and failed trajectories could also identify whether better placement demonstrations or an explicit release-and-retract strategy would address the post-lift failures. Fresh held-out poses would be needed to measure any gains after tuning; the archived locked poses have already been evaluated.

## Report and reproducibility sources

| What to cite or reproduce | Where to find it |
| --- | --- |
| Current training, policies, and evaluation workflow | [Training guide](docs/training.md) · [Local workflow](docs/local-workflow.md) · [Final experiment protocol](docs/final-experiment-protocol.md) |
| Latest experiment archive and provenance | [Locked OOD results](results/ood-generalization-locked-63044005/) · [Evaluation sets](project-files/evaluation/) · [Experiment manifests](experiments/manifests/) |
| Job history, experiment rationale, and negative results | [Research journal](agent-tasks/handoffs/RESEARCH_JOURNAL.md) · [Development chronology](docs/from-first-grasp-to-stable-stack-2026-11-17.md) |
| Earliest physics checks and initial project plan | [Initial project notes](README_updated.md) |
| Qualitative examples of the learned policies | [Comparison videos on three selected poses](results/videos-62743416/) |
| Three-block extension and controller boundaries | [Updated Word report](last_files/DeepLearning_ProjectReport_revised.docx) · [Local recurrent-BC results](results/three-cube-bc-epochs-seed0/) · [Poster/amendment text](docs/three-block-poster-amendment.md) |

The experiment records link metrics to saved pose sets, checkpoints, and VSC jobs. Use the job-specific archive when citing a result. The OOD archive includes pose-set and episode-file hashes and validation results. Model and normalizer provenance is recorded in the [checkpoint manifest](experiments/manifests/actor-lr-ramp400-checkpoint-provenance.json); the large checkpoint files were retained on VSC. For a report figure, the four-condition OOD table supports a comparison of yaw and position robustness. The selected videos illustrate behaviour and the locked archives supply the quantitative success rates.
