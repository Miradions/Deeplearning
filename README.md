# Robotic block stacking in MuJoCo

## Final findings

This completed KU Leuven project trained a simulated ALOHA arm to pick up a movable cube, stack it on a target cube, and release it so the stack remains stable. The experiments compared pure PPO, behaviour cloning (BC) from a scripted expert, and PPO fine-tuned from the cloned policy.

- **Learning from demonstrations improved stacking.** On the locked ±4 cm test, PPO from imitation averaged **87.8%**, compared with **76.0%** for pure PPO. Training on the wider fixed-target distribution reached **595/600 (99.2%)** across three seeds on its own locked test. These are separate pose distributions. [±4 cm test, VSC job 62742200](results/final-test-62742200/) · [Wide-range test, VSC job 62743133](results/final-test-wide-62743133/)
- **Retaining imitation supervision helped the learned policy recover.** In the sustained-BC experiment, final scores were **99%, 96%, and 88%** versus **0% for each matched decay control**. A separate 400-rollout actor learning-rate ramp experiment improved late stability and final retention, but missed the preregistered criteria for reducing initial collapse and recovering faster. Its combined adoption criterion was unmet. [Sustained-BC test, VSC job 63006617](results/sustained-bc-locked-test-63006617/) · [Actor learning-rate comparison](docs/actor-lr-handover-comparison.md)

### Yaw and generalization

The final locked out-of-distribution (OOD) evaluation used **200 matched contexts per condition**. Each learned-policy column pools 600 outcomes across three training seeds. The scripted expert ran 200 episodes per condition.

| Locked condition | 100-rollout ramp | 400-rollout ramp | Scripted expert |
| --- | ---: | ---: | ---: |
| Reference positions and canonical yaw | 571/600 (95.2%) | 589/600 (98.2%) | 198/200 (99.0%) |
| Wider positions only | 514/600 (85.7%) | 547/600 (91.2%) | 190/200 (95.0%) |
| Quarter-turn yaw variants at the same positions | 357/600 (59.5%) | 446/600 (74.3%) | 198/200 (99.0%) |
| Wider positions and quarter-turn yaw variants | 288/600 (48.0%) | 392/600 (65.3%) | 191/200 (95.5%) |

Both ramp groups met the predefined position-only criterion. Both missed the yaw-equivalence and combined generalization criteria. Quarter turns about the vertical axis preserve the horizontal footprint of these cubes, yet the learned policies were sensitive to those equivalent poses. The scripted expert's identical reference and yaw-only scores show that it handled the same variants consistently. The observation encodes cube orientation as a sign-normalized quaternion, which still distinguishes equivalent quarter turns. Whether that encoding caused the performance drop remains unresolved. [Locked OOD analysis, VSC job 63044005](results/ood-generalization-locked-63044005/analysis.json) · [Study design](docs/ood-generalization-expansion.md) · [Observation code](project-files/environments/stacking_env.py)

Placement was the largest single failure category for the 400-rollout group in the combined condition. **108 of its 208 failed episodes** lifted the cube without achieving stable placement. An earlier yaw diagnostic of different policies also recorded frequent incomplete release and continued robot contact. Together these findings make the transition from lift through placement, release, and retraction a specific target for follow-up research. [Locked OOD analysis](results/ood-generalization-locked-63044005/analysis.json) · [Yaw diagnostic, VSC job 63003283](results/yaw-failure-diagnostic-63003283/summary.json)

### Limitations and future research

The demonstrated result is two-block stacking in simulation using privileged state observations. Wider positions reduced success, and the additional yaw challenge exposed a substantial generalization gap. Follow-up research could compare a cube-symmetry-aware orientation encoding against the current quaternion input, or inspect matched trajectories to improve placement and release. A separate held-out evaluation could then quantify yaw and reach improvements independently.

## Historical report guide and handoff

The following guide documents the initial simulator milestones at `a7c0bff`. Its interface and verification notes apply to that snapshot. For the completed training pipeline and later VSC records, see the [training guide](docs/training.md), [agent handoff](agent-tasks/handoffs/LIVE_STATE.MD), and [research journal](agent-tasks/handoffs/RESEARCH_JOURNAL.md). [README_updated.md](README_updated.md) preserves the initial research plan and VSC setup notes.

## Project scope

The project investigates how a simulated ALOHA arm can pick up a movable cube and leave it stably supported by a fixed cube. MuJoCo simulates contacts and dynamics, Gym-ALOHA supplies the ViperX robot and transfer-cube scene, and Gymnasium provides the interface for a future learning agent. The repository develops the problem in stages, from passive contact tests through single-arm actuation, an integrated stacking environment, and a scripted grasp-and-place diagnostic. PPO is the proposed learning baseline.

A useful report question is **how far does the existing simulator and controller pipeline demonstrate the prerequisites for learning stable two-block stacking?** Organize the answer around separate evidence for physics, the Gymnasium task, and active robot manipulation.

## Initial milestones and source files

The initial milestone review used commit `a7c0bff`. Git dates below are commit dates. VSC run observations are recorded separately in the project notes.

| Commit | Date | Work and source |
| --- | --- | --- |
| `231229a` | 2026-11-08 | Repository initialization. |
| `6e144e4` | 2026-11-08 | Simulation setup and two-block contact detection. See the [transfer-cube smoke test](project-files/main.py), [physics scene](project-files/assets/stacking_physics.xml), and [standalone physics test](project-files/scripts/test_stacking_physics.py). |
| `f161c89` | 2026-11-08 | Single-arm control and state extraction. See the [probe wrapper](project-files/environments/aloha_single_arm.py), [actuation check](project-files/scripts/test_aloha_single_arm.py), and VSC diagnosis in sections 15–16 of the [project notes](README_updated.md). |
| `a0e60d3` | 2026-11-08 | Integrated ALOHA two-block scene and Gymnasium environment. See [StackingEnv](project-files/environments/stacking_env.py) and the [integration check](project-files/scripts/test_stacking_env.py). |
| `a7c0bff` | 2026-11-16 | Milestone 4 scripted right-arm grasp, lift, transfer, alignment, lowering, release, and retraction. The latest implementation and diagnostic output are defined in the [scripted grasp-and-place probe](project-files/scripts/test_scripted_grasp_place.py). |

The project notes describe KU Leuven VSC/WICE work under `/data/leuven/394/vsc39425/deep_learning/project/`. The Codex checkout is `/workspace/Deeplearning`. Treat a run as VSC or Codex evidence only when its record identifies the execution environment. The milestone 4 commit identifies where the implementation landed. Its commit message supplies no VSC job ID or run outcome.

## Report structure

### 1. Abstract and introduction

State the manipulation task, the scope of one active arm and two cubes, and the engineering purpose of validating the environment before learning. Summarize the implementation stages and the strongest recorded result. Describe the learning objective as proposed where training evidence is absent.

### 2. Simulation and environment design

Explain how the reusable Gym-ALOHA transfer-cube scene is extended with a fixed target cube. The project creates a temporary asset tree, modifies a temporary copy of the shared scene, and compiles the composite MJCF through MuJoCo. The existing free joint controls the movable red cube. Under the default configuration the target center is `(0.08, 0.50, 0.05)` m and the movable center starts at `(0.20, 0.50, 0.05)` m. The configured cube edge is 0.04 m. Cite [StackConfig and scene construction](project-files/environments/stacking_env.py).

Describe the Gymnasium interface and its measured state.

| Item | Implementation |
| --- | --- |
| Action | Seven float values in `[-1, 1]`. Six set joint-target offsets around the reset configuration and the seventh sets gripper opening. The default arm is right. Joint limits bound the commands, and the other arm holds its reset targets. |
| Observation | 42 float32 values. Fourteen joint positions, fourteen joint velocities, three values each for movable cube position, target position, relative position, and movable cube translational velocity, plus support-contact and open-gripper flags. |
| Stable stack | Cube-to-target contact, gripper open, no cube contact with a gripper finger, XY error at most 0.015 m, height error at most 0.009 m, linear speed at most 0.03 m/s, and angular speed at most 0.5 rad/s. These are configuration defaults. |
| Episode outcome | Success after at least 0.20 s of consecutive stable control steps gives reward +1 and terminates the episode. Other steps yield zero reward. The default cap is 300 control steps, with truncation when the cap is reached without success. |

Explain why the project uses privileged simulator state for the initial task. The preceding single-arm probe has a 31-value observation and uses the upstream transfer environment, so label it separately from the integrated 42-value interface.

### 3. Scripted manipulation method

Describe the milestone 4 diagnostic as a position-only controller over MuJoCo actuators. It uses the midpoint of the right finger geometries, their translational Jacobians, and damped least-squares inverse kinematics to move toward waypoints. The diagnostic drives the paired finger actuators with opposite signed targets. It approaches, closes the gripper, checks the cube's rise, then attempts transfer, alignment, lowering, release, and retraction.

The script uses direct actuator commands and its own end-of-run snapshot rule. It checks final target support, XY and height errors below 0.025 m, and a translational speed threshold of 0.06 m/s. The environment's stricter consecutive-step rule is a separate measurement. Report any scripted outcome using the rule and exact revision that produced it. Several early exits print `STOP` or `FAIL` and return normally, so a zero exit status is insufficient evidence of an end-to-end pass. An intermediate `PASS` can refer only to alignment or contact. Use the final snapshot message and its measurements for an end-to-end result.

### 4. Validation methods and evidence

Run records and the repository serve different purposes. Source files describe cases and thresholds. Terminal transcripts or stored result files establish what ran and what happened. When a historical result appears only in the project notes, attribute it as owner-reported.

| Check | What the report can substantiate with a passing record | Available evidence at the reviewed revision |
| --- | --- | --- |
| Upstream transfer-cube smoke test | The registered environment resets, renders observations, and steps through 100 sampled actions, resetting at episode boundaries as needed. | VSC pass reported by the project owner. The notes describe earlier rendering failures and a later successful run. |
| Standalone MuJoCo physics | An aligned gravity release becomes stable and an off-target release does not meet the criterion. | VSC pass reported by the project owner in sections 14 and 17. |
| Single-arm ALOHA probe | The right arm responds measurably, the left arm stays within tolerance, and the state remains finite with accessible cube coordinates. | Section 17 reports a pass after the `red_box` geom/body lookup correction. Sections 15–16 describe the probe and diagnosis. |
| Integrated stacking environment | Both cube geoms exist, the active arm responds, state values match the declared space, the aligned and off-target passive cases are classified correctly, and the Gymnasium API check passes with rendering excluded. | The check is implemented. Section 17 describes the cases as prepared and awaiting VSC execution. |
| Scripted grasp and place | Diagnostic output can show which stages completed, how far the cube lifted, whether contact survived gripper opening, and the final supported-stack snapshot outcome. | Milestone 4 includes the diagnostic. The reviewed repository contains no outcome log for this check. |
| Learning evaluation | Training curves, held-out success rates, episode returns, and comparisons between policies. | The project notes contain an experimental design. The reviewed tree contains no training entry point, checkpoints, or learning curves. |

The integrated positive case initializes the movable cube above the target and lets gravity bring it into contact. Treat this as a test of success detection. The scripted probe starts from the task reset position and attempts actuator-driven manipulation. Keep the two cases in separate rows when presenting results.

### 5. Results and figures

Organize results in evidence order. Start with the positive and negative physics cases, then report arm displacement, integration/API checks, and any documented scripted stages. Name the source beside each value and label missing outcomes as unverified. A compact results table can use **revision**, **platform**, **case**, **criterion**, **observed value**, **outcome**, and **log location**.

Use architecture and scene figures to explain the implemented system. A useful schematic traces a seven-value action through arm target mapping and MuJoCo to the 42-value observation, contact-based success, and reward. If an existing recorded trajectory is available, show lift, alignment, release, and final support with timestamps. Label conceptual diagrams separately from run-derived figures.

### 6. Discussion and conclusion

Tie each conclusion to the level of validation it addresses. Explain the troubleshooting lessons from Python and `labmaze` wheel compatibility, graphics backend initialization, and the `red_box` geom lookup. Discuss the limits of fixed initial geometry, simulator-only state, a position-only scripted controller, and the distinction between snapshot and sustained stability. Draw the final conclusion from the strongest recorded milestone.

If the course report includes planned experiments, summarize the original PPO baseline and proposed comparisons from sections 5–6 of the project notes. Keep PPO, optional SAC, reward shaping, curriculum learning, and robustness comparisons under proposed methodology unless associated runs can be cited.

### 7. Reproducibility appendix and references

Record the main Git SHA, Gym-ALOHA SHA, platform or VSC job ID where available, Python and package versions, renderer and module settings, exact command, seed or start pose, and the log or artifact path. For this revision the parent pins Gym-ALOHA at `6203fac50be47065056b69094e44308972202258`. The VSC notes mention different Python/PyTorch environments during troubleshooting. Attribute each version to its specific run. Cite [Gym-ALOHA](https://github.com/huggingface/gym-aloha), [MuJoCo](https://mujoco.readthedocs.io/), [Gymnasium](https://gymnasium.farama.org/), and [VSC documentation](https://docs.vscentrum.be/) for the components discussed. Cite the course materials and RL references where used.

These are the existing entry points for identifying historical commands and pairing them with evidence. Paths are relative to the repository root.

```bash
python project-files/main.py
python project-files/scripts/test_stacking_physics.py
python project-files/scripts/test_aloha_single_arm.py
python project-files/scripts/test_stacking_env.py
python project-files/scripts/test_scripted_grasp_place.py
```

The last milestone covered by this historical guide is the scripted manipulation probe in `a7c0bff`. The report can be drafted from the implementation and attributed VSC results above. Any remaining numerical results depend on locating an existing transcript, job log, or other run record for the exact check.
