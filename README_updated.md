# Reinforcement Learning for Robotic Block Stacking on VSC

A research project to train a simulated robotic manipulator to **pick up, place, and stack blocks** using reinforcement learning (RL). The project builds on [Hugging Face Gym-ALOHA](https://github.com/huggingface/gym-aloha), [MuJoCo](https://mujoco.org/), [Gymnasium](https://gymnasium.farama.org/), and [PyTorch](https://pytorch.org/), and targets the **Vlaams Supercomputer Centrum (VSC)** computing infrastructure at KU Leuven.

> **Latest verified status (1 December 2026):** actor-ramp training array 63025329 and evaluation job 63025330 completed. The 400-rollout ramp achieved 97%, 99%, and 98% (588/600; mean 98%) versus 561/600 (93.5%) for the matched 100-ramp controls. Training stability and final performance retention passed; initial-collapse reduction and faster recovery failed, so the combined preregistered adoption rule is **not supported**. The OOD generalization evaluation implementation is committed, including matched deterministic context preparation, provenance validation, expert gating, six-policy evaluation, terminal-state capture, analysis, regression tests, and VSC launch/preflight scripts. OOD sets have not yet been generated on VSC and no jobs have been submitted. See [the verified actor-ramp analysis](docs/actor-lr-handover-comparison.md), [the OOD capability study and VSC instructions](docs/ood-generalization-expansion.md), and [the research journal](agent-tasks/handoffs/RESEARCH_JOURNAL.md).

> **Earlier status (sustained-BC result, before actor-ramp analysis):** sustained BC during PPO is supported on the preregistered random-yaw locked test: 198/200, 192/200, and 176/200 (mean 94.33%) across seeds 0–2, versus 0/200 for each matched decay baseline (jobs 63006616/17). The early post-warm-up collapse still occurs; two of three runs pass the preregistered late stability check. See the verified analysis in [docs/sustained-bc-comparison.md](docs/sustained-bc-comparison.md), its training curves under [results/sustained-bc-locked-test-63006617](results/sustained-bc-locked-test-63006617), and the journal [agent-tasks/handoffs/RESEARCH_JOURNAL.md](agent-tasks/handoffs/RESEARCH_JOURNAL.md). The broad project history and operating rules remain in [AGENTS.md](AGENTS.md) and the lab journal [docs/from-first-grasp-to-stable-stack-2026-11-17.md](docs/from-first-grasp-to-stable-stack-2026-11-17.md).

> **Current local status (16 November 2026):** Environment and scripted stacking checks pass. A PPO training pipeline, experiment configurations, a fixed evaluation set, pinned dependencies and a SLURM launcher are now prepared. Only short pipeline smoke runs have been performed; no successful learned policy or VSC training result is claimed. See sections 19–20 and [the training guide](docs/training.md). Earlier progress entries below are historical.

> **Project status (8 November 2026, ~17:44 CET):** Python 3.11.3, VSC PyTorch 2.1.2 and Gym-ALOHA are installed. The user reports that both the upstream ALOHA smoke test and the standalone two-block MuJoCo stacking/contact tests passed. The one-arm robot actuation/state extraction probe initially failed because `red_box` was incorrectly assumed to be a body name. A corrected wrapper is prepared but not yet verified on VSC. **No robot-controlled stacking or RL training has been completed.** Git initialization on VSC has not been confirmed.

## 1. Project objectives

**Primary goal:** Learn a policy that autonomously stacks blocks into a stable tower using feedback from a physics-based simulation.

**Research objectives:**

1. Establish a working MuJoCo/Gym-ALOHA simulation on VSC.
2. Extend the environment with a block-stacking task, state observations, and measurable success criteria.
3. Train a baseline policy with Proximal Policy Optimization (**PPO**).
4. Evaluate the effect of **reward shaping** and **curriculum learning**.
5. Compare PPO with Soft Actor-Critic (**SAC**) if time and compute resources permit.
6. Test robustness under variations in block placement, mass, friction, and external disturbances.
7. Optionally investigate image-based perception and multi-block tower construction.

**Scope:** The first milestone is **one robotic arm stacking one movable cube on a stationary cube**. Full dual-arm cooperation, camera-only control, and realistic environmental effects are extensions, not prerequisites.

## 2. Technical stack

| Layer | Technology | Purpose |
|---|---|---|
| Physics | MuJoCo | Rigid-body dynamics, gravity, collisions, contact, friction |
| Robotics baseline | Gym-ALOHA | ALOHA robot models and manipulation simulation |
| RL interface | Gymnasium | `reset()`, `step()`, observation/action spaces |
| Learning | PyTorch + Stable-Baselines3 | PPO baseline and optional SAC |
| HPC | VSC + SLURM | Scheduled CPU/GPU experiments |
| Evaluation | NumPy, CSV/TensorBoard, videos | Success, sample efficiency, robustness |

### Existing Gym-ALOHA capabilities and limitations

The upstream package includes **cube transfer** and **peg insertion** tasks for a dual-arm ALOHA robot. Its current implemented observation modes are camera pixels and camera pixels plus robot joint positions. A pure `obs_type="state"` option is **not implemented** in the upstream environment. The custom task will therefore expose the required robot and block state directly through a new Gymnasium wrapper or extension.

Gym-ALOHA is a **simulation environment**, not a pretrained block-stacking policy or a complete RL training pipeline. Its default action space represents 14 values (six joint targets and a gripper value per arm). The block-stacking environment must explicitly decide whether to retain both arms or control only one arm, and must define consistent action scaling.

## 3. System architecture

```text
                   +---------------------------+
                   | PPO / SAC policy (PyTorch)|
                   +-------------+-------------+
                                 |
                       continuous actions
                                 v
                   +---------------------------+
                   | Custom StackingEnv        |
                   | (Gymnasium interface)     |
                   +-------------+-------------+
                                 |
                                 v
                   +---------------------------+
                   | MuJoCo / Gym-ALOHA        |
                   | robot + blocks + physics  |
                   +-------------+-------------+
                                 |
                 state, contacts, rewards, termination
                                 |
                                 +------> RL policy
```

**Proposed episode:** Reset robot and object positions → approach block → grasp → lift → align over target → release → wait for stability → terminate on success, failure, or time limit.

### Observations

Use low-dimensional, privileged simulator states initially:

- Robot joint positions and velocities.
- Gripper position/opening.
- End-effector pose and optionally velocity.
- Position, orientation, and linear/angular velocity of each block.
- Relative displacement between moving block, target block, and gripper.
- Optional contact/grasp indicators.

Normalize continuous inputs using known bounds or running statistics. Specify a fixed observation vector shape and a `gymnasium.spaces.Box` with appropriate `dtype` and bounds.

**Later extension:** Add rendered RGB observations and a CNN policy; do not require image-based learning for the initial baseline.

### Actions

The initial action interface should be continuous, e.g. joint-position targets plus a gripper command. Enforce physical joint limits and explicitly convert normalized policy outputs to valid actuator targets. An optional higher-level end-effector control scheme would require inverse kinematics or a controller.

## 4. Task and reward design

### Two-block baseline

- One cube is already on the table at a target position.
- A second cube starts at a randomized reachable position.
- The robot must place the movable cube on the target cube and **release it**.
- Success requires the upper cube to remain supported and approximately aligned for a configurable settling interval.

Define numerical geometric thresholds, contact checks, and settling duration in configuration; these require empirical validation.

### Proposed shaping terms

\[
r_t = w_r r_{\mathrm{reach}} + w_g r_{\mathrm{grasp}} + w_l r_{\mathrm{lift}} + w_a r_{\mathrm{align}} + w_s r_{\mathrm{stable}} - \lambda c_t
\]

| Term | Intended signal | Implementation caution |
|---|---|---|
| Reach | Reduced distance to movable cube | Reward *progress* instead of endlessly rewarding proximity |
| Grasp | Secure gripper/block contact | Prefer one-time milestone or transition reward |
| Lift | Block rises above table | Reward height progress; avoid holding-height exploits |
| Align | Block approaches target position/orientation | Account for XY error and appropriate vertical clearance |
| Stable | Released block remains stacked | Primary success bonus after a settling period |
| Penalties | Collisions, dropped blocks, excessive movement | Do not penalize necessary gripper/table contact |

**Reward-design rule:** Do not repeatedly award full grasp/lift bonuses every timestep. Otherwise the agent may learn to hold a block indefinitely instead of stacking it. Reward weights are **hyperparameters**, not established constants.

### Termination

- **Success:** upper cube released, supported, and stable through a defined interval.
- **Failure:** unrecoverable drop, out-of-bounds state, or other explicitly defined failure.
- **Truncation:** maximum control steps exceeded (initial experiment: 150–300 steps, to be tuned).

## 5. Curriculum learning

| Stage | Task | Success metric |
|---|---|---|
| 1 | Reach, grasp, lift one cube | Grasp/lift success rate |
| 2 | Place movable cube onto a stationary cube | Stable two-cube stack rate |
| 3 | Randomize spawn positions and target orientation | Generalization success rate |
| 4 | Stack more than two cubes | Maximum stable tower height |
| 5 | Vary mass, friction and apply external forces | Stability under held-out conditions |

Start with simpler initial states and expand their distributions as performance improves. Keep a **fixed independent evaluation set** so that progress across curriculum stages is comparable.

## 6. RL algorithms and experiments

### Baseline: PPO

Use **Stable-Baselines3 PPO** with an MLP policy for state observations. PPO is a practical first baseline: it does not require a large persistent replay buffer, and its implementation and diagnostics are established.

Illustrative initial parameters (tune rather than assume optimal):

| Parameter | Initial choice |
|---|---|
| Policy | `MlpPolicy` |
| Learning rate | `3e-4` |
| Rollout steps (`n_steps`) | `2048` |
| Batch size | `64` |
| Initial training budget | `1_000_000` environment steps |
| Device | CPU for small-MLP initial benchmark; benchmark GPU if useful |

### Comparison: SAC

SAC is off-policy and reuses prior transitions from a replay buffer, often improving sample efficiency in continuous-control tasks. Memory usage and replay capacity must be monitored. Compare with PPO using equal environment-interaction budgets and multiple seeds.

### Planned ablations

1. Sparse success-only reward vs shaped reward.
2. Direct end-to-end stacking vs curriculum learning.
3. PPO vs SAC (if resources allow).
4. Fixed physical parameters vs randomized friction/mass.
5. Optional state observations vs RGB-based observations.

**Evaluation metrics:** success rate on held-out episodes, mean episodic return, training timesteps to a target success rate, stack height, settling duration, and robustness under randomized conditions. Report results across multiple seeds with uncertainty intervals, not only a single best run.

## 7. VSC storage and compute strategy

**Check your own quotas; the values below are approximate default allowances and may differ by cluster/account.** Refer to the [official VSC documentation](https://docs.vscentrum.be/) and course instructions for current policies.

| Location | Approximate default | Intended use |
|---|---:|---|
| `$VSC_HOME` | 3 GiB | Shell config and very small files |
| `$VSC_DATA` | 75 GiB | Source, environment, important checkpoints and results |
| `$VSC_SCRATCH` | 500 GiB | Temporary training artifacts and logs |
| `$VSC_SCRATCH_NODE` | Depends on node | Job-local temporary files |

Scratch may be purged according to retention rules: **copy important results to persistent storage promptly**. Storage quotas are separate from allocated RAM and GPU VRAM.

A low-dimensional state vector of 64 float32 values occupies **256 bytes per observation**, or approximately **256 MB for one million observations** before overhead or additional transition fields. One uncompressed 640 × 480 RGB image occupies **921,600 bytes**, or roughly **922 GB for one million images**. Avoid saving full-resolution frames from every training step.

**Storage practices:**

- Use existing cluster Python/PyTorch modules when compatible.
- Use `pip --no-cache-dir` and avoid duplicating large CUDA installations.
- Keep only selected best/recent checkpoints.
- Store logs as compact metrics; render videos for evaluation only.
- Keep large replay buffers in allocated RAM or appropriately managed scratch files, not automatically in GPU VRAM.
- Run heavy simulation/training in SLURM-allocated compute jobs, **not on login nodes**.
- Benchmark simulation steps/second before reserving long GPU jobs; MuJoCo dynamics and small MLPs may be CPU-bound.

## 8. Current repository layout and planned modules

The existing workspace is **not** called `block_stacking`; it is located at:

```text
/data/leuven/394/vsc39425/deep_learning/project/
├── .venv/                       # existing Python 3.13 environment
├── gym-aloha/                   # cloned upstream repository
│   ├── gym_aloha/
│   ├── tests/
│   ├── pyproject.toml
│   └── README.md                 # upstream package README
├── project-files/
│   └── main.py                   # user's project entry point
└── README.md                     # this project-level README (copy here)
```

Keep custom code in `project-files/` and avoid overwriting the upstream `gym-aloha/README.md`. The following additions are **planned**:

```text
project-files/
├── main.py
├── environments/
│   ├── stacking_env.py          # Gymnasium interface [TODO]
│   ├── robot_control.py         # actuator scaling and action mapping [TODO]
│   └── reward.py                # shaping, termination and success [TODO]
├── assets/
│   └── stacking_scene.xml       # custom MuJoCo scene [TODO]
├── agents/
│   ├── train_ppo.py             # baseline training [TODO]
│   ├── train_sac.py             # optional comparison [TODO]
│   └── evaluate.py              # held-out evaluation [TODO]
├── configs/
│   └── training.yaml            # reproducible settings [TODO]
└── scripts/
    └── train.slurm              # compute job definition [TODO]
```

If the existing simulation asset or robot code needs modification, prefer a documented fork or an extension rather than editing upstream files without tracking changes.

## 9. VSC installation and verification

### 9.1 Known system state

From the VSC terminal in `project/`, the following has been observed:

```text
Python:       3.13.1
PyTorch:      2.9.1+cu128
Gymnasium:    ModuleNotFoundError before installation
MuJoCo:       ModuleNotFoundError before installation
Gym-ALOHA:    editable installation attempted, unsuccessful
labmaze:      wheel build failed
Failure:      error: command 'bazel' failed: Permission denied
```

The lines showing `copying labmaze/assets/...` are not themselves failures. The decisive error is the inability to execute Bazel during `labmaze`'s source build. Do **not** conclude that the VSC storage quota caused this failure; the shown error is a process execution/permission problem. Python 3.13 may contribute by forcing a source build when a matching `labmaze` wheel is unavailable, but that is not proven until wheel availability and permissions are checked.

### 9.1a Additional diagnostic observations (8 November 2026, 16:37 CET)

On a WICE interactive node (`k28i14`), the project owner reported:

```text
Loaded modules: cluster/wice/interactive only
python --version: Python 3.9.25
command -v bazel: no result
pip download --only-binary=:all: --no-deps labmaze:
  downloaded labmaze-1.0.6-cp39-cp39-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
```

**Interpretation:** The binary-wheel path is possible for Python 3.9, but upstream Gym-ALOHA requires Python >=3.10. The download does not prove availability of a compatible wheel for Python 3.10–3.13 or prove Bazel is unavailable inside a build-isolated environment. The previous Python 3.13/PyTorch module combination was not loaded in this shell. Do not install Gym-ALOHA into Python 3.9.

**Next diagnostic commands (no installation yet):**

```bash
module spider Python
module spider PyTorch-bundle
ls -la .venv/bin/python*
cat .venv/pyvenv.cfg
```

Select a compatible interpreter and PyTorch module combination before rechecking wheel availability from that interpreter.

### 9.2 Inspect modules, interpreter, and quota

Run the following from the project root:

```bash
cd /data/leuven/394/vsc39425/deep_learning/project
# If a virtual environment is active, deactivate it first:
# deactivate
module spider Python
module spider PyTorch-bundle
module list
python --version
printf 'DATA=%s\nSCRATCH=%s\n' "$VSC_DATA" "$VSC_SCRATCH"
command -v myquota >/dev/null && myquota || true
```

Find a **mutually compatible** Python/PyTorch combination, preferably Python 3.10 (the version suggested by Gym-ALOHA's upstream README) or another version for which binary dependencies exist. The installed `PyTorch-bundle/2.9.1-foss-2025a-CUDA-12.8.0-whl` currently selects Python 3.13.1; **do not expect its PyTorch binary to work when loaded into a different Python interpreter**.

**Important:** `gym-aloha`'s project metadata permits Python `>=3.10,<4.0`, but this is not proof that all transitive dependencies ship wheels for Python 3.13.

### 9.3 Preferred installation path: compatible environment without source compilation

1. Discover a Python module and PyTorch build with matching interpreter versions. Do not invent module names; use `module spider` to identify those offered on the assigned cluster.
2. Activate the selected module(s) and verify `python --version` and `import torch`.
3. Create an isolated environment with a descriptive name:

```bash
cd /data/leuven/394/vsc39425/deep_learning/project
# Load this verified WICE module first (in a new shell):
module load PyTorch-bundle/2.1.2-foss-2023a-CUDA-12.1.1
# Create the virtual environment only if it does not yet exist:
python -m venv --system-site-packages .venv-aloha
source .venv-aloha/bin/activate
python -m pip --version
python -c 'import torch; print(torch.__version__)'
```

`--system-site-packages` is appropriate only when the loaded modules were built for the same Python interpreter. If there is no compatible PyTorch module, use a separate isolated installation approach sanctioned by VSC; avoid reinstalling the full CUDA stack without checking quotas.

Before installing, test whether `labmaze` can be satisfied **without** a source build:

```bash
python -m pip download --only-binary=:all: --no-deps labmaze -d /tmp/labmaze-wheel-check
```

If this reports that no matching distribution exists, it does **not** mean `labmaze` is impossible to run; it means there is no compatible binary wheel available through the configured package index for this interpreter/platform. Prefer a Python version with a supported binary wheel, or consult HPC support about supported source builds and executable paths.

Then try installing the local source:

```bash
python -m pip install --no-cache-dir -e ./gym-aloha
```

Do not reinstall over a partially incompatible environment if `pip check` reports conflicts.

### 9.4 If Bazel still fails

Capture diagnostics rather than repeating the same installation:

```bash
command -v bazel || true
# If a bazel executable exists:
# ls -l "$(command -v bazel)"
# bazel --version
python --version
python -m pip --version
python -m pip check
```

Possible causes include a non-executable Bazel binary, a `noexec` filesystem for a temporary installation path, or incompatible source-build requirements. `Permission denied` alone does not identify which case applies. If a matching prebuilt wheel is unavailable and Bazel is blocked by cluster policies, ask VSC support for an approved build method instead of changing system permissions or copying binaries into restricted locations.

### 9.5 Verify imports

```bash
source .venv-aloha/bin/activate
python -c 'import gymnasium; print("Gymnasium:", gymnasium.__version__)'
python -c 'import mujoco; print("MuJoCo:", mujoco.__version__)'
python -c 'import dm_control; print("dm_control OK")'
python -c 'import gym_aloha; print("gym_aloha OK")'
python -m pip check
```

Successful `import` statements are only dependency checks; they do not prove the simulated physics or headless rendering works on the allocated compute node.

### 9.6 Simulation smoke test

Put this in `project-files/main.py` (from the project root):

```python
import gymnasium as gym
import gym_aloha  # registers environments


def main():
    env = gym.make("gym_aloha/AlohaTransferCube-v0")
    try:
        observation, info = env.reset(seed=42)
        print("Observation space:", env.observation_space)
        print("Action space:", env.action_space)

        for _ in range(100):
            action = env.action_space.sample()
            observation, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                observation, info = env.reset()
        print("Simulation smoke test passed")
    finally:
        env.close()


if __name__ == "__main__":
    main()
```

Launch it on a **compute node allocated through VSC/SLURM**, not the login node:

```bash
cd /data/leuven/394/vsc39425/deep_learning/project
source .venv-aloha/bin/activate
python project-files/main.py
```

For headless GPU rendering, `MUJOCO_GL=egl` may work on a GPU compute node with functioning NVIDIA EGL libraries; CPU backend options depend on installed graphics support. Gym-ALOHA's current pixel observations can trigger rendering even if no video is saved.


### 9.6a Rendering-backend troubleshooting (8 November 2026)

**Observed:** Running `python project-files/main.py` inside `.venv-aloha` fails while loading `dm_control._render.pyopengl.osmesa_renderer`. The exception is `AttributeError: 'NoneType' object has no attribute 'glGetError'`. This does **not** establish a defect in Gym-ALOHA or in the `labmaze` installation. The initial smoke test has **not passed**.

OSMesa needs a usable system OpenGL/OSMesa shared library. Determine what is available before installing or modifying packages:

```bash
# Load the VSC module BEFORE activating the virtual environment in a new terminal.
module load PyTorch-bundle/2.1.2-foss-2023a-CUDA-12.1.1
source .venv-aloha/bin/activate
echo "MUJOCO_GL=$MUJOCO_GL PYOPENGL_PLATFORM=$PYOPENGL_PLATFORM"
ldconfig -p 2>/dev/null | grep -Ei 'OSMesa|libEGL|libGL\.so' || true
module spider Mesa
python - <<'PYCODE'
import ctypes.util
for lib in ('OSMesa', 'EGL', 'GL'):
    print(lib, ctypes.util.find_library(lib))
PYCODE
```

**Additional diagnostic results (8 November 2026, 17:06 CET):** In the current WICE shell, `ctypes.util.find_library` returned `OSMesa: None`, `EGL: libEGL.so.1`, and `GL: libGL.so.1`. `nvidia-smi` returned `No devices were found`. These results strongly suggest that **the current environment lacks discoverable OSMesa and has no allocated NVIDIA GPU**. They do not imply that EGL can render without a suitable device, nor that OSMesa is unavailable across all WICE modules. Do not reinstall Gym-ALOHA on this evidence.

Check the available Mesa-related modules and, if one explicitly supplies `libOSMesa.so`, load it **before** starting a fresh Python process:

```bash
module spider Mesa
module avail 2>&1 | grep -Ei 'mesa|osmesa' || true
# Only if a suitable Mesa module is identified and loaded:
python - <<'PYCODE'
import ctypes.util
print('OSMesa:', ctypes.util.find_library('OSMesa'))
PYCODE
MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa python project-files/main.py
```

If no supported OSMesa library is available, contact VSC support for the approved software-rendering module, or request a **GPU-allocated compute session** and test EGL there. An existing `libEGL.so.1` alone does not establish an operational rendering device.

**Alternative:** On a GPU-allocated compute node with functioning NVIDIA/EGL drivers, set `MUJOCO_GL=egl` and `PYOPENGL_PLATFORM=egl` **before starting Python**. Verify GPU availability with `nvidia-smi`. Loading CUDA modules does not itself allocate a GPU. Do not use `egl` as a guaranteed solution on an arbitrary CPU-only interactive node.

```bash
# Only inside a GPU allocation with compatible EGL libraries:
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl python project-files/main.py
```

If OSMesa and EGL are both unavailable, ask VSC support which OpenGL/Mesa modules or rendering approach are supported on the allocated node. Avoid `sudo` and unverified system-library modifications.

### 9.7 Baseline PPO API (design example; not yet runnable)

Once `project-files/environments/stacking_env.py` is implemented, an agent can use an interface similar to:

```python
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from environments.stacking_env import StackingEnv  # TODO: implement

env = StackingEnv()
check_env(env)

model = PPO(
    "MlpPolicy", env,
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=64,
    device="cpu",
    verbose=1,
)
model.learn(total_timesteps=1_000_000)
model.save("stacking_ppo")
env.close()
```

Training must use a scheduler-allocated compute node. When making `train.slurm`, choose an actual available partition/cluster using the VSC documentation and current account permissions; do not copy an arbitrary SLURM example without validating it.

## 10. Development milestones

- [x] Clone Gym-ALOHA into the VSC project folder and create the initial virtual environment.
- [x] Confirm VSC PyTorch bundle imports successfully on Python 3.13.1.
- [ ] Initialize the project-level Git repository and make the first commit.
- [x] Install `labmaze==1.0.6` from a Python 3.11 wheel without Bazel.
- [x] Complete Gym-ALOHA setup (reported by project owner; full verification output not retained in this README).
- [x] Confirm Python 3.11.3 and PyTorch 2.1.2 import under the WICE modules and `.venv-aloha`.
- [ ] Confirm account storage quota and appropriate compute allocation.
- [x] Run upstream Gym-ALOHA smoke test on an allocated VSC compute node (reported passed by project owner; backend/version not independently recorded).
- [ ] Create a two-cube MuJoCo scene and a single-arm action interface. (Physics-only scene and regression script prepared; not yet executed on VSC; robot action interface remains pending.)
- [ ] Implement `StackingEnv` with state observations and correct Gymnasium termination semantics.
- [ ] Verify reward and success checks using scripted trajectories.
- [ ] Run Stable-Baselines3 `check_env` and unit tests.
- [ ] Train and evaluate PPO with multiple seeds.
- [ ] Compare sparse vs shaped rewards and direct vs curriculum learning.
- [ ] Compare SAC if resources permit.
- [ ] Test randomization and disturbances; record evaluation videos.
- [ ] Produce plots, quantitative results, and a final report/poster.

## 11. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Dependency conflicts on shared HPC modules | Pin compatible versions; smoke-test environment before training |
| `labmaze` Bazel `Permission denied` on Python 3.13 | Check binary-wheel availability and interpreter compatibility; if building is unavoidable, request an HPC-supported compilation approach |
| Rendering failure in headless jobs | Validate EGL or supported CPU backend in allocated compute session |
| Slow simulation | Profile environment steps/s; reduce rendering/resolution; parallelize if appropriate |
| Sparse-reward learning fails | Add progress-based shaping and curriculum; verify milestones |
| Reward hacking | Require release and stable support; instrument reward components |
| Storage quota exceeded | Use state observations; avoid storing every frame; rotate checkpoints |
| Model overfits one arrangement | Randomize scenes during training; evaluate on held-out configurations |
| Excessive scope | Complete two-block state-based PPO before adding SAC, vision, or disturbances |

## 12. Git version control and progress tracking

The project root (`/data/leuven/394/vsc39425/deep_learning/project/`) should be the Git repository root. The cloned `gym-aloha/` directory is an independent upstream repository and is excluded from this project's commits initially. Record its revision for reproducibility:

```bash
cd /data/leuven/394/vsc39425/deep_learning/project
git -C gym-aloha rev-parse HEAD
```

Initialize tracking after copying `.gitignore` into the project root:

```bash
cd /data/leuven/394/vsc39425/deep_learning/project
git init
git branch -M main
git add .gitignore README.md project-files/
git diff --cached --stat
git commit -m "Initialize block stacking project"
```

Do not commit virtual environments, credentials, SLURM logs, training checkpoints, or large rendered videos. To publish, create an empty GitHub repository and add its SSH remote, after setting up authentication:

```bash
git remote add origin git@github.com:YOUR_USERNAME/robotic-block-stacking.git
git push -u origin main
```

**Development workflow:** implement a small change, run its relevant test, update the milestone checklist and progress log below, then commit the code and README together. Git records history but does not automatically update README content; documentation must be edited or updated by a configured script/automation.

### Progress log

| Date | Verified progress | Next action |
|---|---|---|
| 2026-11-08 | Gym-ALOHA cloned; Python 3.13 virtual environment created; VSC PyTorch import verified; `labmaze` installation blocked by Bazel permission error | Diagnose interpreter/wheel compatibility and Bazel execution permissions |
| 2026-11-08 | Git initialization procedure and `.gitignore` prepared in documentation; **not yet executed or verified on VSC** | Copy files to VSC, initialize Git, inspect staged files, and make first commit |
| 2026-11-08 16:37 CET | WICE interactive shell has Python 3.9.25 without a loaded Python/PyTorch module; `bazel` not on PATH; `labmaze==1.0.6` CPython 3.9 wheel downloaded successfully. This does not resolve Gym-ALOHA installation. | Inspect available Python/PyTorch modules, select Python >=3.10, and retry binary wheel test in the selected environment |
| 2026-11-08 16:39–16:40 CET | `module spider` confirmed `Python/3.11.3-GCCcore-12.3.0` and `PyTorch-bundle/2.1.2-foss-2023a-CUDA-12.1.1` are exposed for `cluster/wice/interactive`. They were subsequently loaded together and PyTorch import was verified at 16:41 CET. | Load PyTorch bundle; check automatically selected Python, PyTorch import, and wheel availability before creating `.venv-aloha` |
| 2026-11-08 16:41 CET | Loading `PyTorch-bundle/2.1.2-foss-2023a-CUDA-12.1.1` selected Python 3.11.3 and PyTorch 2.1.2. `import torch` printed `2.1.2`; CUDA module 12.1.1 was present. GPU availability, `.venv-aloha`, Gym-ALOHA installation, and MuJoCo execution remain unverified. | Create `.venv-aloha` with `--system-site-packages`, verify PyTorch import, test CPython 3.11 `labmaze` wheel, then install/verify Gym-ALOHA |
| 2026-11-08 16:47 CET | `.venv-aloha` verified with Python 3.11.3, PyTorch 2.1.2, and pip 22.3.1. | Keep module-loading order documented for fresh shells |
| 2026-11-08 16:49 CET | Downloaded and installed `labmaze==1.0.6` from the CPython 3.11 manylinux wheel; no Bazel build required. | Install remaining Gym-ALOHA dependencies |
| 2026-11-08 16:50 CET | Inspected upstream package constraints for MuJoCo, Gymnasium, dm-control, and imageio. | Install and verify Gym-ALOHA |
| 2026-11-08 (later) | Project owner reported that Gym-ALOHA setup finished successfully; no installation transcript or simulation rollout was supplied for independent verification. | Run cube-transfer reset/step smoke test on an allocated VSC compute node |
| 2026-11-08 17:06 CET | `OSMesa` was not discoverable with `ctypes.util.find_library`; `EGL` and `GL` were discoverable as `libEGL.so.1` and `libGL.so.1`; `nvidia-smi` reported no devices. The OSMesa smoke test remains blocked. | Check a suitable Mesa/OSMesa module on WICE or obtain an allocated GPU node to test EGL; do not reinstall Python dependencies |

### Required module-loading order — every new VSC shell session

> **Important:** Load the VSC PyTorch module **before** activating `.venv-aloha`. The virtual environment was created with `--system-site-packages` and relies on the module-provided **Python 3.11.3 and PyTorch 2.1.2**. Activating `.venv-aloha` in a fresh shell without first loading the bundle can result in missing PyTorch dependencies or incompatible paths. Do **not** activate the old Python 3.13 `.venv` for this project setup.

```bash
cd /data/leuven/394/vsc39425/deep_learning/project

# 1. Load the underlying VSC software environment FIRST.
module load PyTorch-bundle/2.1.2-foss-2023a-CUDA-12.1.1

# 2. Activate the project virtual environment SECOND.
source .venv-aloha/bin/activate

# 3. Verify both the interpreter and PyTorch.
python --version
python -c 'import torch; print("PyTorch:", torch.__version__)'
python -m pip --version
```

**Verified on 8 November 2026 at 16:47 CET:** Python `3.11.3`, PyTorch `2.1.2`, and pip `22.3.1` from `.venv-aloha/lib/python3.11/site-packages/pip`.

**Verified at 16:49 CET:** The CPython 3.11 `manylinux2014_x86_64` wheel for `labmaze==1.0.6` downloaded successfully and `pip install --no-cache-dir --only-binary=:all: labmaze==1.0.6` completed successfully. The prior Bazel failure therefore does not block this particular dependency in the new environment. The project owner subsequently reported that Gym-ALOHA setup completed; this is separate from verifying the simulation by running an episode.

**Upstream `gym-aloha/pyproject.toml` dependency constraints inspected at 16:50 CET:**

| Package | Declared version constraint |
|---|---|
| Python | `^3.10` |
| MuJoCo | `>=3.0.0,<3.9.0` |
| Gymnasium | `>=0.29.1,<2.0.0` |
| dm-control | `>=1.0.15,<1.1.0` |
| imageio (ffmpeg extra) | `>=2.34.0,<3.0.0` |

Gym-ALOHA setup is complete and the owner subsequently reported a passing runtime smoke test; retain the earlier error log below for troubleshooting history. Avoid commands that unnecessarily reinstall the HPC PyTorch/CUDA stack.

### Rendering diagnostics update — 8 November 2026, after 17:06 CET

The initial Gym-ALOHA smoke test did **not** pass: `dm_control` failed to initialize the PyOpenGL OSMesa backend (`AttributeError: 'NoneType' object has no attribute 'glGetError'`). On the interactive node, `ctypes.util.find_library` reported `OSMesa: None`, `EGL: libEGL.so.1`, and `GL: libGL.so.1`; `nvidia-smi` reported `No devices were found`. These checks do not establish that OSMesa is absent from every installed module or that EGL rendering is functional.

`module spider Mesa` revealed a **candidate** aligned with the current GCCcore 12.3.0 environment: `Mesa/23.1.4-GCCcore-12.3.0`. Its OSMesa build and runtime behavior remain unverified. Test it **after loading the PyTorch bundle and activating `.venv-aloha`**, without replacing the existing Python/PyTorch setup:

```bash
module load Mesa/23.1.4-GCCcore-12.3.0
python - <<'PYCODE'
import ctypes.util
for name in ('OSMesa', 'EGL', 'GL'):
    print(f'{name}: {ctypes.util.find_library(name)}')
PYCODE
printf 'Mesa root: %s\n' "$EBROOTMESA"
find "$EBROOTMESA" -name 'libOSMesa.so*' 2>/dev/null
MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa python project-files/main.py
```

If the Mesa module cannot be loaded, inspect `module spider Mesa/23.1.4-GCCcore-12.3.0` and `module list` for conflicts. If OSMesa remains unavailable, ask VSC support about a supported software-rendering build, or use an allocated GPU node with a verified EGL driver. **Do not mark the smoke test completed until reset/step succeeds.**

### Next implementation gate

1. In each new terminal session, load the VSC PyTorch module **before** activating `.venv-aloha` (see above).
2. Run the upstream cube-transfer smoke test on an allocated VSC compute node (§9.6); this is the next outstanding verification gate.
3. Record the package versions (`python -m pip freeze`) and the upstream commit (`git -C gym-aloha rev-parse HEAD`) for reproducibility.
4. After the smoke test passes, implement the custom two-block MuJoCo scene and state-based Gymnasium wrapper.
5. Validate observation/action spaces and scripted reward/success conditions before starting PPO.

## 13. References

- [Hugging Face Gym-ALOHA](https://github.com/huggingface/gym-aloha)
- [MuJoCo documentation](https://mujoco.readthedocs.io/)
- [Gymnasium documentation](https://gymnasium.farama.org/)
- [Stable-Baselines3 documentation](https://stable-baselines3.readthedocs.io/)
- [VSC documentation](https://docs.vscentrum.be/)
- KU Leuven *Deep Learning: Project* and *KUL-HPC for deep learning task* course materials (2026).

---

**Target deliverable:** A reproducible, evaluated reinforcement-learning baseline for simulated robotic block stacking, accompanied by learning curves, success metrics, robustness tests, and a clear account of VSC resource use.


## 14. Milestone 1 — two-block MuJoCo physics validation (8 November 2026)

**Update:** The project owner reports that the upstream Gym-ALOHA reset/step simulation now passes after resolving the rendering configuration. This establishes an operational starting point for robot integration. The exact final Mesa configuration is not yet recorded; please capture the loaded modules in a future reproducibility log.

**New files prepared (not yet copied to VSC or executed there):**

- `project-files/assets/stacking_physics.xml`: a standalone MuJoCo table, fixed target cube, and free movable cube, using gravity, masses, friction, and collisions. This is a *physics unit-test scene without the robot*, not the final training environment.
- `project-files/scripts/test_stacking_physics.py`: tests an aligned release above the target against an off-target release, requiring cube-to-cube contact, geometric alignment, a low-speed criterion, and a continuous settling interval. Thresholds are initial test constants, not validated stacking metrics.

**Important architecture distinction:** MuJoCo is the physics engine; Gym-ALOHA supplies the existing simulated robot, assets and manipulation tasks; Gymnasium provides the RL `reset`/`step` interface; PyTorch / Stable-Baselines3 will train a PPO policy. The upstream transfer-cube test verifies infrastructure; it does not implement block stacking.

After copying both new files into the documented locations, use the verified environment activation order:

```bash
cd /data/leuven/394/vsc39425/deep_learning/project
module load PyTorch-bundle/2.1.2-foss-2023a-CUDA-12.1.1
module load Mesa/23.1.4-GCCcore-12.3.0  # use only if this was your working renderer module
source .venv-aloha/bin/activate
python project-files/scripts/test_stacking_physics.py
```

This script uses MuJoCo's physics API without calling `render()`; it does not require a rendering backend. A passing result confirms the simplified stacking geometry behaves as expected under gravity, **not** that the ALOHA arm can grasp or stack. If the test fails, inspect its terminal output before changing success thresholds.

**Next engineering milestone:** First validate single-arm actuation and privileged-state extraction on the upstream transfer scene; then integrate the target cube into Gym-ALOHA's existing XML scene and task code while preserving its robot model and actuator mapping. Then implement a state-based Gymnasium `StackingEnv` with one-arm actions, gripper-release/contact checks, correct termination/truncation semantics, and scripted tests, before starting PPO.

**Progress log:**

| Date | Observation / change | Verification |
|---|---|---|
| 2026-11-08, after 17:06 CET | User reports upstream Gym-ALOHA simulation passed following graphics troubleshooting | User-reported pass; runtime details pending |
| 2026-11-08 | Two-block physics XML and positive/negative regression test drafted | XML well-formed and Python syntax checked locally; MuJoCo runtime test pending on VSC |


## 15. Milestone 2 — one-arm ALOHA control probe (8 November 2026)

**Progress:** The project owner confirmed both the upstream robot simulation and the standalone two-cube physics/detection test passed. No trained policy exists yet. The two new source files below are **prepared, but have not yet been executed on VSC**.

- `project-files/environments/aloha_single_arm.py`: wraps the upstream ALOHA cube-transfer environment, takes a 7-value normalized action (six *joint-target deltas around reset*, plus one gripper target), keeps the other arm at its reset targets, and returns 31 simulator-state values: 14 generalized joint positions, 14 velocities, and the existing red cube's 3D position. This is a diagnostic bridge, **not the final two-cube stacking environment**.
- `project-files/scripts/test_aloha_single_arm.py`: checks that the right arm moves measurably, the left arm stays approximately stationary, state observations remain finite, and the red cube can be located. It does not test grasping, stacking or RL.

**Required environment order on every new VSC session:**

```bash
cd /data/leuven/394/vsc39425/deep_learning/project
module load PyTorch-bundle/2.1.2-foss-2023a-CUDA-12.1.1
module load Mesa/23.1.4-GCCcore-12.3.0  # only if this is the verified rendering setup
source .venv-aloha/bin/activate
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa  # only for the verified working OSMesa setup
python project-files/scripts/test_aloha_single_arm.py
```

The upstream code itself uses MuJoCo through `dm_control`. Its transfer task exposes 14 normalized/absolute controls (seven per arm) and internally renders images at each step. The wrapper intentionally accesses privileged physics state through `env.unwrapped._env.physics` as a temporary integration mechanism; it depends on internal upstream details and should be pinned to a known Gym-ALOHA Git commit. The upstream transfer reward is *not* used as a stacking reward.

**If the test passes:** integrate the fixed target cube into an ALOHA scene; implement geometric/contact success checks, an explicitly defined stacking reward, proper episode termination, and `check_env` before PPO.

**Git milestone:** after confirming the test, run `git add README.md project-files/environments/aloha_single_arm.py project-files/scripts/test_aloha_single_arm.py`, then `git commit -m "Add ALOHA single-arm control and state probe"`.


## 16. Milestone 2 runtime diagnosis and correction (8 November 2026, ~17:44 CET)

**Observed failure:** `test_aloha_single_arm.py` failed at `physics.model.name2id("red_box", "body")` with an object-not-found error. This is a naming error in our probe: `red_box` is a **geom** contact name in upstream Gym-ALOHA's transfer task, not a confirmed **body** name. The upstream transfer task stores its one free cube as seven generalized coordinates after the robot's first 16 qpos entries (`qpos[16:23]`). The patched probe reads `qpos[16:19]` as cube XYZ and validates the expected state length, avoiding the incorrect body-name lookup. This indexing is specific to the upstream transfer scene and will need reworking for the eventual two-block stacking scene.

The patch also applies control joint limits using MuJoCo `jnt_qposadr` indices, rather than guessed joint names. The upstream Gymnasium passive environment-checker warning (reset observation outside declared observation space) is **separate from the crash** and should be investigated before RL training; it is not automatically fixed by this patch. The `dm_control` rendering shutdown messages were secondary exceptions caused by the abrupt error and may disappear when the test exits cleanly.

**Correction not yet executed on VSC.** Replace `project-files/environments/aloha_single_arm.py` using the updated milestone-2 fix package; the test script is included unchanged for convenience. Then run:

```bash
python project-files/scripts/test_aloha_single_arm.py
```

A pass verifies only **one-arm control, stationary other-arm behavior within tolerance, and simulator state extraction**, not grasping, stacking, or reinforcement learning. If the test still fails, retain the exact traceback and inspect `physics.model.jnt_qposadr`, `physics.model.nq`, and model names before making further assumptions.


## 17. Milestone 3 — ALOHA robot + two-block stacking task (8 November 2026)

**Verified prior milestones (reported by project owner):** The standalone two-block stability tests and the fixed single-arm ALOHA control/state probe pass on VSC. This new milestone is **prepared but has not yet been executed on VSC**.

**Files:**

- `project-files/environments/stacking_env.py` defines `StackingEnv` and `StackConfig`. It loads Gym-ALOHA's existing transfer-cube MJCF scene via `dm_control.mjcf`, adds a **fixed blue target cube** to the same world body at `(0.08, 0.50, 0.05)`, and compiles one physics model. It leaves upstream Gym-ALOHA files unchanged. Its single movable cube is the existing red box with its `red_box_joint` free joint. The static cube edge is 0.04 m; dimensions and placements are provisional and must be checked against the actual table and robot reach.
- `project-files/scripts/test_stacking_env.py` verifies robot actuation, existence of both geoms, a 42-value state observation, a seven-value right-arm action interface, a positive gravity-assisted stack, a negative off-target release, and Gymnasium `check_env`.

**Design details:** The 42-element state observation includes 14 normalized robot positions, 14 velocities, two block XYZ vectors, relative XYZ, movable cube XYZ velocity, and two flags (support contact and active-gripper opening). The action contains six arm joint-target offsets relative to reset and a gripper opening command. The unused arm is held at its reset joint targets. The new task avoids the upstream image rendering on each physics step and does not use the upstream transfer reward.

**Stack success (provisional):** The movable and fixed cube must touch, align within 1.5 cm horizontally and 0.9 cm vertically, move slowly, and be released from grippers. Success requires these conditions continuously for 0.20 s. Success triggers `terminated=True`; exceeding 300 action steps triggers `truncated=True`. A sparse reward of +1 is returned only when success is achieved. In particular, **the positive test directly spawns the free cube above the target**: this does not demonstrate that the ALOHA robot can grasp, lift or place it. Actual robot-guided stacking and PPO are future milestones.

**Run inside a WICE compute allocation, after loading modules before the venv:**

```bash
cd /data/leuven/394/vsc39425/deep_learning/project
module load PyTorch-bundle/2.1.2-foss-2023a-CUDA-12.1.1
module load Mesa/23.1.4-GCCcore-12.3.0  # only if this was your verified renderer setup
source .venv-aloha/bin/activate
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa  # only for your working setup
python project-files/scripts/test_stacking_env.py
```

A failure should be diagnosed from the exact exception and scene/model state; **do not assume the generated MJCF scene or reset coordinates are correct before the VSC test passes**. In particular inspect MJCF include parsing, table height, MuJoCo contact geometry, and whether `red_box_joint` retains its name after compilation. No package reinstall is needed for normal scene issues.

After the test passes, commit the milestone via `git add README.md project-files/environments/stacking_env.py project-files/scripts/test_stacking_env.py && git commit -m "Integrate ALOHA two-block stacking scene"`.

**Next milestone:** Add scripted grasp/placement trajectories or a verified reachable start-state curriculum, introduce reward shaping and randomized resets, then train and evaluate PPO with multiple seeds. Do not start a 1-million-step training run until the environment checker and scripted scenarios pass.


## 18. Local Windows setup and verification (16 November 2026)

The repository root now declares the pinned `gym-aloha` submodule in `.gitmodules`. For a fresh clone, use:

```powershell
git clone --recurse-submodules https://github.com/Miradions/Deeplearning.git
Set-Location Deeplearning
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .\gym-aloha
```

Run the simulator and focused checks from the repository root:

```powershell
.\.venv\Scripts\python.exe project-files\main.py
.\.venv\Scripts\python.exe project-files\scripts\test_stacking_physics.py
.\.venv\Scripts\python.exe project-files\scripts\test_aloha_single_arm.py
.\.venv\Scripts\python.exe project-files\scripts\test_stacking_env.py
```

**Verified locally on Python 3.11.9 / Windows:** Gym-ALOHA 100-step smoke test, standalone MuJoCo physics tests, single-arm control/state probe, and integrated stacking-environment tests all passed. `pip check` reported no broken requirements. The single-arm probe still emits Gymnasium warnings that its returned observation can fall outside the declared observation space; this pre-existing issue should be resolved before RL training. Gymnasium's checker also warns that the stacking observation space has infinite bounds.

At this initial setup checkpoint, the integrated stacking test's positive case dropped the movable cube above the target; it did **not** show that the robot could grasp/place blocks. Scripted robot placement and the PPO entry point were added subsequently, as described below.

## 19. Corrected control and scripted placement (16 November 2026)

Joint targets now accumulate with bounded lead and joint limits. The environment also
offers a four-value end-effector action mode with top-down inverse kinematics. The
pinch point is defined between the finger pads; both 4 cm cubes rest at centre
height z = 0.02 m on the table. The 51-value observation includes orientation,
contacts and target lead. Success requires released, flat, supported, stable stacking.
The shaped reward reports reach/grasp/lift/align/stable terms; sparse mode is retained.

Locally verified in `.venv-aloha`: Gymnasium and Stable-Baselines3 environment
checkers pass for the tested action modes. The new scripted expert acts through
`env.step()` and passed 20/20 randomized episodes, all through the **placed** branch
(target support before release), not by dropping from above. The earlier actuator-level
diagnostic is archived in `project-files/scripts/legacy/` and its `.bak` copy is removed.
These checks demonstrate scripted behavior, not learned behavior.

## 20. PPO pipeline and VSC preparation (16 November 2026)

`project-files/agents/train_ppo.py` loads complete YAML experiment configs, runs
seeded parallel environments with observation normalization, and records CSV and
TensorBoard logs. It saves matching model/normalization pairs periodically and at
completion, evaluates fixed start poses, and supports checkpoint resume and lift-to-stack
weight transfer. `project-files/agents/evaluate.py` evaluates saved models with frozen
normalization statistics.

Six configs cover a tiny smoke check, shaped/sparse lift, shaped/sparse stacking,
and randomized stacking. Experiment configs use seeds 0/1/2 and explicit budgets.
`project-files/evaluation/eval_set_v1.json` contains 20 fixed poses generated with
seed 20261116. It is used for validation/checkpoint selection, not an untouched test set.

Dependencies are pinned in `requirements*.txt`. `train.slurm` prepares the wICE
module environment and launches one seed per array task on CPU cores. The
[training guide](docs/training.md) explains setup, short allocated checks, training,
transfer, equal-budget comparisons, checkpoint resume and saved artifacts.

A local 256-transition PPO smoke run completed using two spawned workers and
created checkpoints, model/normalization pairs and logs. Integration checks cover
real PPO updates, fixed evaluation data, checkpoint resume, lift-to-stack transfer
and evaluation without changing observation statistics. These are engineering
checks only. Full experiments, Linux module/package verification, actual SLURM
submission and VSC throughput measurements remain to be done on the cluster.

## 21. Local inspection tools

The [local workflow guide](docs/local-workflow.md) covers scripted playback,
small pipeline checks, local throughput measurement, saved-policy viewing/video
export, and PNG/SVG plots with a generated Markdown report. No VSC connection is
needed for these tools. `benchmark.slurm` prepares a later 1/4/16-worker VSC study;
it has not been submitted. A [presentation outline](docs/presentation-outline.md)
separates verified local engineering evidence from pending learning results.

Local tool checks passed, including deterministic policy playback matching the
evaluation rollout, seed aggregation without duplicate-seed inflation, and actual
benchmark transition counting. A short local 1/2-worker benchmark, smoke-policy
video and plot/report exports were generated under ignored `runs/` directories.
They are functionality checks, not successful learned stacking or VSC results.
