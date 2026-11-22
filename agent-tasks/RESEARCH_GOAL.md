# Research Goal — Autonomous Robotic Block Stacking

## 1. Primary Research Objective

Develop an autonomous robotic system that uses **one robotic arm to construct the tallest possible stable tower from a collection of randomly positioned blocks** in a physics-based simulation.

The robot must learn to grasp, manipulate, orient, position and release blocks while maximizing the final tower height without compromising structural stability.

The objective is not merely to stack a predefined number of blocks in a predetermined configuration, but to learn a strategy that determines **how individual blocks should be positioned and oriented to maximize the achievable height of a stable structure**.

## 2. Core Research Question

**How can a reinforcement-learning agent learn to construct the maximum-height stable tower from randomly positioned blocks using a single robotic arm?**

The agent must balance competing objectives:

- **Height:** Maximize the final tower height.
- **Stability:** Ensure the constructed tower remains standing after the robot releases the blocks.
- **Manipulation:** Learn to grasp, rotate, transport and accurately place blocks.
- **Planning:** Determine suitable block orientations and stacking configurations.
- **Robustness:** Perform reliably across randomized initial block positions, orientations and configurations.

A taller tower is not necessarily a better result if it collapses. The agent must learn the relationship between height, geometric alignment, support and stability.

## 3. Task Definition

### Robotic system

- A single ALOHA robotic arm.
- MuJoCo physics simulation.
- Continuous control of the robotic manipulator and gripper.
- Reinforcement learning as the primary learning framework.

### Environment

The environment contains multiple movable blocks with randomized initial positions and orientations.

The initial task can use blocks of identical dimensions, with later experiments introducing different block geometries and sizes.

The agent must construct a vertical stack using the available blocks.

### Agent capabilities

The agent should eventually learn to:

1. Identify and approach an appropriate block.
2. Grasp the block securely.
3. Lift and transport it.
4. Rotate or reorient it when advantageous.
5. Choose an appropriate position on the existing structure.
6. Place and release it without causing a collapse.
7. Continue stacking until no further stable height can be achieved or the episode terminates.

The agent should not be restricted to one predetermined block-placement strategy.

## 4. Optimization Objective

The primary objective is to maximize the height of the final stable structure.

Conceptually:

\[
\max_\pi \;\mathbb{E}[H_{\mathrm{stable}}]
\]

where:

- \(\pi\) is the learned robotic control policy.
- \(H_{\mathrm{stable}}\) is the final height of the constructed tower that remains stable after the robot releases the blocks.
- The expectation covers randomized initial conditions.

A tower that collapses during or after construction must not be rewarded as a successful maximum-height structure.

### Height versus stability

The agent should be allowed to discover trade-offs between height and stability.

For example, a non-cubic rectangular block may be placed vertically to increase height, but this reduces its support footprint and can increase the probability of toppling.

Alternatively, placing the block horizontally may produce a shorter but more stable structure.

The agent should learn which configuration provides the highest achievable stable tower under the given physical conditions.

**Important:** For perfect cubes, rotating the cube by 90° does not change its height. Meaningful height-versus-orientation trade-offs require non-cubic blocks or other geometric variations.

## 5. Current Implementation

The existing project has already established:

- A functional ALOHA/MuJoCo robotic manipulation environment.
- Single-arm end-effector control.
- Grasping, lifting, placement and release.
- Stable two-block stacking detection.
- PPO training with curriculum learning.
- Behaviour cloning from a scripted expert.
- PPO initialized from imitation learning.
- Randomized block-placement experiments.
- VSC/SLURM training and evaluation infrastructure.

The strongest reported PPO-from-imitation configuration achieved 595/600 successful stacks in the wide-range fixed-target two-block experiment.

However, training reliability decreases significantly when both block positions are randomized.

The current implementation is therefore a foundation for the broader tower-construction objective, **not yet a solution to maximum-height multi-block stacking**.

## 6. Learning Methods

The project is **not restricted to PPO**.

PPO is the current baseline because it has already been implemented and extensively tested.

Other methods may be investigated when they offer a plausible improvement in:

- Stacking success rate.
- Generalization to randomized environments.
- Training stability.
- Sample efficiency.
- Maximum stable tower height.

Candidate approaches include:

- PPO with improved curricula or reward functions.
- Behaviour cloning and imitation-assisted reinforcement learning.
- Soft Actor-Critic (SAC).
- Demonstration-assisted off-policy reinforcement learning.
- Hierarchical reinforcement learning for multi-stage stacking.
- Goal-conditioned policies or planning-assisted control.

These methods are **tools for achieving the research objective**, not separate end goals.

Algorithm comparisons should be justified by their potential contribution to reliable and increasingly complex tower construction.

## 7. Development Milestones

### Milestone 1 — Reliable two-block stacking

Train a single arm to stack one movable block onto another under randomized initial positions.

**Success criterion:** Consistently high stable-stacking success across independent training seeds and unseen initial conditions.

### Milestone 2 — Generalized block manipulation

Extend the learned behavior to randomized block orientations, different grasp configurations and controllable block rotation.

**Success criterion:** Reliable grasping, reorientation and placement without dependence on a fixed initial pose.

### Milestone 3 — Multi-block tower construction

Introduce three or more movable blocks.

The robot must repeatedly grasp, transport and place blocks while preserving the stability of the partially constructed tower.

**Success criterion:** Stable towers with progressively increasing numbers of blocks.

### Milestone 4 — Height optimization

Introduce blocks with different geometries, including rectangular cuboids.

Allow the agent to choose block orientation and placement to maximize stable tower height rather than simply maximizing the number of stacked blocks.

**Success criterion:** The policy achieves greater stable tower heights than predefined placement baselines under comparable conditions.

### Milestone 5 — Robustness and generalization

Evaluate performance under variations in:

- Initial positions and orientations.
- Block dimensions and masses.
- Surface friction and contact properties.
- Robotic starting configurations.
- External disturbances.

**Success criterion:** Reliable tower construction on held-out configurations with quantified uncertainty.

## 8. Evaluation Metrics

### Primary metric

**Maximum stable tower height**

Measure the vertical height of the constructed structure after a predefined settling period and complete release by the robot.

### Secondary metrics

| Metric | Purpose |
|---|---|
| Stable tower completion rate | How often the constructed structure remains stable |
| Number of successfully stacked blocks | Construction progress |
| Mean final stable height | Average performance across episodes |
| Maximum achieved stable height | Best observed construction |
| Normalized height efficiency | Achieved stable height relative to a defined geometric benchmark |
| Collapse rate | Structural reliability |
| Placement accuracy | Manipulation precision |
| Robustness across random seeds | Learning consistency |
| Training sample efficiency | Environment interactions required to learn |
| Completion time | Efficiency of the construction process |

Height should be measured from the physical tower geometry rather than inferred only from the number of blocks.

## 9. Research Principles

1. Keep the final objective independent of the learning algorithm.
2. Prioritize real task performance over training reward.
3. Distinguish stable placement from temporary support by the gripper.
4. Measure tower height only under clearly defined stability conditions.
5. Increase task complexity progressively.
6. Preserve reproducible experimental configurations.
7. Evaluate across randomized environments and independent seeds.
8. Record successful and unsuccessful methods.
9. Compare proposed improvements against existing baselines.
10. Use the VSC infrastructure to support controlled experiments rather than computational scaling without evaluation.

## 10. Final Deliverable

A reproducible reinforcement-learning system that controls a single simulated robotic arm to **construct the tallest stable tower it can from randomly positioned blocks**.

The final system should demonstrate that the agent can make manipulation and placement decisions that balance additional height against the risk of structural instability.

The final research report should document the learning approach, environment design, training process, performance, robustness, limitations and comparison against baseline strategies.