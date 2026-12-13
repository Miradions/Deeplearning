# Project discussion outline

Draft material for the coach/poster/report. This is a status presentation, not a
claim that PPO has learned to stack. Replace pending sections with real VSC results
after the experiments. Do not present smoke-test curves as learning evidence.

## 1. Problem

- One ALOHA arm picks up a movable red cube and places it on a fixed blue cube.
- Goal: learn the behavior with PPO from low-dimensional simulator state.
- Initial scope: two cubes and fixed starts; then randomized cube positions/yaw.

Visual: the scripted simulation or a recorded scripted demonstration.

## 2. Verified simulation

- Joint commands accumulate instead of remaining near the reset pose.
- Top-down inverse kinematics and an explicit pinch point support XYZ actions.
- Success requires support, release, alignment, low motion and a flat cube.
- Locally, the scripted expert passed all 20 fixed evaluation poses.
- This establishes solvability and detector behavior; it is not learned performance.

Visual: a scripted placement video and the positive/negative detector checks.

## 3. Learning design

- PPO with PyTorch/SB3; 51 state values and four end-effector/gripper actions.
- Observation normalization, separately logged reward terms, periodic checkpoints.
- Curriculum: lifting first, then transfer to stacking.
- Three independent seeds and matched-budget sparse/shaped comparisons.
- Fixed held-out validation poses select checkpoints; reserve a separate final test
  set for final generalization claims.

## 4. Compute methodology

- Local machine: development, correctness tests, playback and presentation figures.
- VSC: full training and simulation-throughput experiments.
- Benchmark worker counts 1/4/16, separate startup from timed simulation steps.
- Pending: measured VSC throughput, allocation/credit usage and actual training time.

## 5. Results to add after VSC runs

- Held-out success/grasp rates and mean return for each seed.
- Learning curves with variation across independent seeds.
- Sparse versus shaped rewards at equal total interaction budgets.
- Direct training versus curriculum, counting the lift-stage interactions too.
- Evaluation videos of the saved policies using their matching normalization files.

Use generated PNG/SVG figures from the results-review folder. Label negative
results and failure stages explicitly rather than selecting only successful videos.

## 6. Discussion and next steps

- Current evidence: simulation works; training plumbing works; full learning is pending.
- Ask the coach about exploration, curriculum and the planned demonstration-based fallback.
- Extensions after the baseline: randomized physical parameters, pushes and more cubes.
- Record poster feedback and explain resulting changes in the report.
