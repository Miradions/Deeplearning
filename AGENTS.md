# AGENTS.md — complete project briefing for AI assistants

## Current operating requirements (added 2026-12-07)

- **New learned three-cube result (2026-12-15):** a separate GRU128 recurrent-imitation model, seed 0, trained locally on 363 successful expert scenes from 400 attempts. Clean BC for 80 epochs scored **91/100 complete three-cube towers** (Wilson 95% 83.8–95.2%) versus 74/100 at 40 epochs on a fresh paired test; exact McNemar p=0.000221. Both placements and 50 stable withdrawal steps are required. This is one new recurrent-BC seed with sequencer assistance and a static blue base, not an update to historical PPO models. The preceding BC/DAgger variant collapsed to 0/100 and is preserved. New model: `runs/three-cube-bc-epochs-seed0/round0-epoch80.pt` (weights + normalization together); portable backup: `runs/three-cube-bc-epochs-seed0/three-cube-gru80-model-bundle.zip`. Results: `results/three-cube-bc-epochs-seed0/`; video: `results/videos-three-cube-recurrent-20261215/`. Journal J-040/J-041 and `docs/three-block-poster-amendment.md` explain reporting limits.
- **Local execution / recovered models (owner update 2026-12-15):** prefer local work using `.venv-aloha\Scripts\python.exe`. This PC has 16 logical CPU cores and an RTX 4060 Laptop GPU (8 GB); the existing torch environment is CPU-only, sufficient for MuJoCo evaluation. The owner recovered all three original actor-ramp-400 runs in a WeTransfer archive; final model and normalizer hashes match the research provenance exactly. They now live under ignored `runs/ppo_from_bc_seed{0,1,2}_20261201T.../`. `run-three-cubes-local.ps1 -AllSeeds` evaluated them: ordinary two-cube 30/30 each; full three-cube towers 0/30 each, despite first-placement 30/30 each. Archive: `results/three-cube-policy-local-20261215-all-seeds/`. Second-placement target Z hits the frozen normalizer's +10 clip; this is a measured distribution shift, not a proven sole cause. Do not silently retrain or patch statistics when testing historical policies. See journal J-037 and `docs/three-cube-diagnostic.md`.
- **No direct VSC access from an AI assistant.** Do not attempt SSH, remote terminals, VSC Open OnDemand authentication, VS Code remote sessions, or request credentials/authenticated sessions. The project owner submits every VSC job manually. Continue all possible code, documentation, repository and local checks without pausing for VSC access.
- **Use self-contained SLURM workflows.** Do not give the owner long sequences of individual Python, Bash, or environment-setup commands. Create a complete `.slurm` job (and, for multi-stage workflows, one `.sh` launcher) that loads the verified modules, activates `.venv-aloha`, sets the project directory and MuJoCo/runtime variables, validates dependencies/inputs/checkpoint provenance, runs required tests and work, saves logs/results/metadata, and exits nonzero on any failed gate. Connect dependent stages with `afterok`; use job arrays for independent seeds.
- **Keep resource use grounded in this repository.** Use the verified wICE `batch` partition, account `lp_deeplearning_gt_2026b`, modules and resource history. Keep MuJoCo simulation and tests on CPU unless benchmark evidence supports GPU use. GPU training must explicitly verify CUDA in the allocated job and preserve resumable checkpoints.
- **Current OOD state:** development job 63038307 passed (expert feasibility 95% position-only, 97% combined); locked job 63043485 failed in the pre-episode hash comparison and ran zero locked episodes. Hash fix commit `bee418e` is not runtime validated on VSC yet. `run-ood-locked-pipeline.sh` submits a CPU preflight and submits the locked evaluator only with `afterok`; the owner must pull and launch it manually. Preserve the locked sets and preregistered criteria.
- **Current fallback model:** retain actor-ramp-400 seed 1 as the fallback (198/200, 99% on its previous locked test); OOD robustness is not yet verified. Do not select or replace the fallback using OOD outcomes until the locked study is analyzed.
- **Continuation launcher edits:** preserve the existing user edits to `evaluate-vsc39425-seed2-continuation.slurm` and `run-vsc39425-seed2-continuation.sh`.

Read this whole file before doing anything in this repository. It is written for an AI
assistant (Codex, Copilot, Cursor, Claude, ChatGPT, …) that has **no other context**. It
summarises everything done up to **2026-11-30**: what the project is, how the code and
cluster work, every experiment with its job IDs and results, the rules we follow, known
pitfalls, and what is pending. The detailed, append-only lab journal is
`docs/from-first-grasp-to-stable-stack-2026-11-17.md` (HTML copy alongside); section
numbers below refer to it.

---

## 1. Project in one paragraph

A KU Leuven deep-learning course project: a simulated **ALOHA robot arm** (MuJoCo physics,
Gym-ALOHA assets) must **pick up a 4 cm red cube and stack it on a 4 cm blue target cube**,
release it and leave a stable stack. Policies act on a 51-value state vector (no camera)
and output 4 continuous actions. We compared three methods: (1) pure PPO with a curriculum,
(2) imitation of a scripted expert (behaviour cloning, "BC"), and (3) **PPO initialised from
the imitation policy with a decaying imitation loss** ("PPO from imitation"). Method 3 is
the best: 87.8% vs 76% (pure PPO) on an untouched ±4 cm test, and **99.2% (595/600)** on an
untouched wide-range test (X ±5, Y ±10 cm) where pure PPO models score 28–38.5%. With
**both cubes randomly placed**, one of three seeds reaches 99% but two collapsed and had
not recovered within 3M steps; two follow-up experiments are prepared (section 11 below).

---

## 2. People, repository, branches, workflow

- GitHub: `https://github.com/Miradions/Deeplearning`. **Work on branch `improving`** (default
  branch is `main`; do not push to `main` or force-push without asking).
- Local machine: Windows, repo at `c:\Deeplearning`. Python env with all dependencies:
  `.venv-aloha\Scripts\python.exe` (the plain `.venv` and system Python lack SB3/MuJoCo).
- Cluster: **VSC (Vlaams Supercomputer Centrum), cluster `wice`, partition `batch`,
  account `lp_deeplearning_gt_2026b`**. Project directory on VSC:
  `$VSC_DATA/deep_learning/project` = `/data/leuven/394/vsc39402/deep_learning/project`.
  New VSC terminals open in `~`; always `cd $VSC_DATA/deep_learning/project` first.
- VSC job environment (in every `.slurm` file):
  `module load PyTorch-bundle/2.1.2-foss-2023a-CUDA-12.1.1`,
  `module load Mesa/23.1.4-GCCcore-12.3.0`, `source .venv-aloha/bin/activate`,
  `MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa`, one thread per BLAS library.
- Versions: Python 3.11, torch 2.1.2, **stable-baselines3 2.4.1** (the fine-tuning trainer
  copies SB3 2.4.1's `PPO.train` and refuses other versions), MuJoCo via dm_control.
- **Division of labour that has worked:**
  - Code is written and tested **locally**, then committed and pushed to `improving`. If
    the local runtime cannot run the tests, commit and push the tests with clear run
    instructions so a separate host can execute them. The
    project owner wants the assistant to commit and push local work itself, without asking.
  - The user runs on VSC: `git pull origin improving`, then `sbatch …` or one of the
    `run-*.sh` pipeline scripts.
  - Results are copied into `results/<name>-<JOB>/` **on VSC**, committed and pushed from
    there. Always `git pull origin improving` on VSC **before** committing results, to avoid
    merges.
  - Large artifacts (`runs/`, `*.zip` models, checkpoints) stay on VSC and are git-ignored.
    Only small JSON/CSV/logs and presentation videos go into Git.
- A run directory is announced in each training log as a line `RUN_DIR=/vsc-hard-mounts/...`.
  Launchers find runs with `sed -n 's/^RUN_DIR=//p' <log>.out`.
- Commit message footer used by the assistant: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

---

## 3. The simulated task (exact settings)

Code: `project-files/environments/stacking_env.py` (`StackConfig`, `StackingEnv`),
`rewards.py`, `kinematics.py`, `scripted_policy.py`.

- Control rate 50 Hz; `max_steps` 300 (6 s). Cube edge 0.04 m. Table z = 0.
- **Target (blue) cube**: static body at `target_xyz = (0.08, 0.50, 0.02)` m by default.
  Optional randomisation (added 2026-11-18): `target_xy_jitter`, `min_cube_separation`
  (default 0.10 m centre distance).
- **Movable (red) cube**: nominal `(0.20, 0.50, 0.02)`; randomised by `spawn_xy_jitter`
  (half-ranges) and `spawn_yaw_jitter` (rad).
- Start poses passed to `env.reset(options={'movable_pose': p})` have **7 values**
  (x, y, z, qw, qx, qy, qz; target stays at `target_xyz`) or **9 values** (+ target x, y).
- Action mode used everywhere: `action_mode: ee` → 4 actions in [-1, 1]: dx, dy, dz of the
  gripper "pinch point" target (×`ee_delta_limit` = 1 cm per step, target may lead the
  hand by at most `ee_max_lead` = 3 cm) and gripper (−1 closed … +1 open; opening command =
  (a+1)/2). Top-down IK (yaw 0) is done by the environment; the policy does not learn IK.
- **Start pose of the arm**: "easy ready pose", pinch at `(0.20, 0.50, 0.08)` m, directly
  above the nominal cube. The original ready pose `(0.14, 0.50, 0.18)` was only used in the
  first lift-only runs. **All stacking results use the easy ready pose.**
- Workspace box for the commanded pinch: X 0–0.32, Y 0.32–0.68, Z 0.018–0.25 m.
- Observation (51 floats, `OBS_LAYOUT`): arm joint pos (6), arm joint vel (6), gripper
  opening (1), pinch pos (3), cube pos (3), cube quaternion w,x,y,z (4), cube lin vel (3),
  cube ang vel (3), target pos (3), pinch→cube (3), cube→goal (3), contacts (left pad,
  right pad, cube-on-target, cube-on-table) (4), joint lead (6), pinch lead (3).
- **Success** (all for 0.2 s = 10 consecutive steps): cube supported by the target,
  xy error ≤ 1.5 cm, z error ≤ 0.9 cm, tilt ≤ 5°, linear speed ≤ 0.03 m/s, angular
  speed ≤ 0.5 rad/s, gripper opening ≥ 0.65 and no robot geometry touching the cube.
- **Reward** (`rewards.py`, "shaped"): staged score, per-step reward = score/6 − 1 (in
  [−1, 0]); success ends the episode at 0. Stage 0: reach = 1−tanh(5·d) minus a small
  closed-gripper penalty; stage 1 (grasped): 2 + lift; stage 2 (lifted clear): 3 + align
  (path-aware distance to the stacked goal); stage 3 (resting on target): 4 + stable
  (0.5·open + 0.25·released + 0.25·flat). Failure (cube out of reach / physics error):
  reward −min(remaining steps + 1, 100) and termination. `carry_flatness_weight` is an
  optional, tested-but-not-adopted variant (default 0).
- Observation normalisation: SB3 `VecNormalize`, `norm_obs: true`, `clip_obs: 10`,
  no reward normalisation.

## 4. The scripted expert

`project-files/environments/scripted_policy.py`, class `ScriptedStackPolicy`. Hand-written
phase machine that reads the **same 51-value observation**: approach (3 cm above cube,
centred within 4 mm) → descend → close (wait until both pads touch **and ≥ 8 steps**) →
lift → carry (move, wait to settle, measure, correct; within 2 mm) → lower until the cube
touches the target → release (open, stop pressing) → retreat. It steers the *commanded*
target (dead-beat). It has hidden memory (phase, step counters, latched waypoints) — this
is why memoryless imitation of it is hard.
Measured: 50/50 on ±4 cm; 20/20 with X ±5, Y ±10 cm, yaw ±45°; 396/400 wide range;
594/600 both cubes random. Its rare failures at far reach are cubes set down ≈ 5.1–6°
tilted (limit 5°).

---

## 5. Code map (what to use)

| Purpose | File |
|---|---|
| Environment, config, sampling (`sample_start`, `split_start`) | `project-files/environments/stacking_env.py` |
| Reward | `project-files/environments/rewards.py` |
| Expert | `project-files/environments/scripted_policy.py` |
| Shared helpers (config load, eval sets, rollout, `sb3_actor`) | `project-files/agents/common.py` |
| Pure PPO training (method 1) | `project-files/agents/train_ppo.py`, launchers `train.slurm`, `continue-stacking.slurm`, `compare-*.slurm` |
| Evaluate one run | `project-files/agents/evaluate.py` |
| Demonstrations | `project-files/scripts/collect_expert_demos.py` (`--config`, `--episodes`, `--seed`, `--min-success-rate`) |
| Imitation (method 2) | `project-files/agents/train_bc.py` (`--drop-failed-demos`, `--obs-std-floor`) |
| PPO from imitation (method 3) | `project-files/agents/train_ppo_from_bc.py` (`--bc-run`, `--critic-warmup-rollouts`, `--actor-lr-ramp-rollouts`, `--bc-coef`, `--bc-decay`, `--init-std`, `--continue-from`) |
| Paired final test of many runs | `project-files/scripts/evaluate_final_test.py` (Wilson CIs, |Y| bands, exact McNemar) |
| Pose-set generator | `project-files/scripts/make_eval_set.py` (refuses to overwrite; `--target-jitter-x/-y` writes 9-value poses) |
| Videos | `project-files/agents/watch_policy.py --video …`, launcher `make-videos.slurm` |
| Diagnostics | `audit_policy.py`, `audit_bc_errors.py`, `evaluate_gripper_snap.py`, `scripts/blind_grasp.py`, `scripts/expert_vs_student.py` |
| Diagnostic runtime guard | `project-files/scripts/check_diagnostic_runtime.py` (fails on dependency-pin mismatch) |
| Configs | `project-files/configs/bc_stack4cm.yaml`, `bc_stack_wide.yaml`, `bc_stack_both.yaml`, `stack_randomized.yaml` (prepared, never trained) |
| Tests | `project-files/tests/*.py` (unittest), `project-files/scripts/test_stacking_env.py` |

Pipelines (submit everything with `afterok` dependencies): `run-wide-pipeline.sh`,
`run-both-pipeline.sh`, `run-both-fixes.sh`.

---

## 6. Methods (how to explain them)

**Method 1 — pure PPO with curriculum.** SB3 PPO, MLP 64×64 (separate actor/critic),
4 parallel envs, n_steps 512, batch 256, 10 epochs, lr 3e-4, γ 0.99, λ 0.95, clip 0.2,
entropy 0.01, target KL 0.02. Curriculum (each stage initialised from the previous one,
`--init-from`): lift → stacking at ±1 → ±2 → ±3 → ±4 cm cube offsets, zero yaw.

**Method 2 — behaviour cloning.** Expert demonstrations (obs, action recorded before each
step), episode-level 80/20 split (split seed 20261127), fresh normalizer fitted on training
episodes then frozen, same 64×64 actor, MSE on raw actor mean, Adam lr 1e-3, batch 256,
40 epochs, seeds 0/1/2. No PPO, no simulator during fitting.

**Method 3 — PPO from imitation** (`train_ppo_from_bc.py`): start from the BC actor; keep
the BC normalizer **frozen**; Gaussian std reset to 0.3 (learned afterwards); first
`critic_warmup_rollouts` (default 10 = 20,480 steps) train only the critic (code asserts the
actor and std do not change); then PPO with an added imitation loss
`1.0 × 0.99^k × MSE(actor mean, expert action)` on 256 random training demonstrations per
minibatch (k = post-warm-up rollouts; half-life ≈ 69 rollouts ≈ 141k steps). All PPO
hyperparameters as in method 1. Before training, the run must reproduce the BC student's
per-pose evaluation exactly (`INITIAL_SUCCESSES=… REPRODUCED=True`).
New option (2026-11-20): `--actor-lr-ramp-rollouts R` — after the critic-only phase the
actor's learning rate ramps 0 → full over R rollouts (separate optimizer parameter groups;
PIRLNav-style hand-over). `--continue-from RUN` continues a finished run for
`--total-timesteps` more with no imitation loss, after reproducing its final evaluation.

---

## 7. Evaluation rules we follow (keep them)

- Deterministic actor mean, frozen normalizer, fixed saved pose sets.
- Report **final checkpoints**. "Best" checkpoints are selected on the same poses they are
  scored on and are optimistic; never present them as test results.
- Development sets are used for monitoring; **untouched test sets are generated from a new
  seed and used once** for a locked comparison, then no longer called untouched.
- Paired comparisons on identical poses (exact McNemar), Wilson 95% intervals.
- **Pre-declare** the decision rule for each experiment in the journal before running it.
- Change **one factor at a time**; preserve and report negative results.
- Every pose-set/demo seed must be new. Seed registry (do not reuse):

| Seed | Use |
|---|---|
| 20261116 | `eval_set_v1` (20 poses, X ±5, Y ±10, yaw ±45°) |
| 20261118 | `lift_check_1cm_v1` |
| 20261119 | `lift_check_2cm_v1` |
| 20261120 | `position_only_v1` (50, X ±5, Y ±10, no yaw) — wide **development** set |
| 20261121 | `rotation_only_v1` |
| 20261122 | (±3 cm set on VSC, presumed) |
| 20261123 | `stack_check_4cm_v1` (50, ±4 cm) — 4 cm development set (copy in `results/controlled-comparisons-*/entropy-branch0/eval_set.json`) |
| 20261124 | `flatness_final_200_v1` (used) |
| 20261126 / 20261127 | 4 cm demonstrations / BC split seed |
| 20261190 | `stack_test_4cm_v1` (200) — used |
| 20261191 | wide demonstrations |
| 20261192 | `stack_test_wide_v1` (200) — used |
| 20261193 | `stack_dev_both_v1` (50) — both-random development set |
| 20261194 | `stack_test_both_v1` (200) — used |
| 20261195 | both-random demonstrations |
| 20261196 | `stack_test_both_v2` (200) — reserved for `run-both-fixes.sh` |
| 20261197 | `stack_dev_both_vsc39425_v1` (50) — reserved for fresh current-account workflow |
| 20261198 | fresh both-random expert demonstrations — reserved for current-account workflow |
| 20261199 | `stack_test_both_vsc39425_v1` (200) — reserved fresh test for current-account workflow |
| 20261200 | `stack_test_both_vsc39425_continue_s2_v1` (200) — used once by paired continuation test 62901554 |
| 20261201 | yaw-randomized scripted-expert validation set (100) — prepared for matched spatial-randomization comparison |
| 20261202 | yaw-randomized expert demonstrations (600) — reserved |
| 20261203 | both-random yaw development set (50) — reserved |
| 20261204 | both-random yaw locked test set (200) — reserved; commit before training/use |
| 20261205 | zero-yaw matched-control demonstrations (600) — reserved |
| 20261206 | zero-yaw expert validation set (100) — reserved |
| 20261207 | `stack_test_both_retention_v1` (200) — used by jobs 62920697/62953591 |
| 20261208 | yaw-failure diagnostic matched position/target contexts (50) — reserved |
| 20261209 | yaw-failure diagnostic movable-yaw draws (50) — used by job 63003283 |
| 20261210 | `stack_dev_both_sustained_bc_v1` (50) — reserved for sustained-BC comparison |
| 20261211 | `stack_test_both_sustained_bc_v1` (200) — reserved fresh locked test for sustained-BC comparison |
| 20261212 | `stack_dev_both_yaw_actor_ramp400_v1` (50) — used by actor LR ramp comparison |
| 20261213 | `stack_test_both_yaw_actor_ramp400_v1` (200) — used once by actor LR ramp comparison |
| 20261214 | OOD position/yaw symmetry master contexts (100 development contexts) — reserved |
| 20261215 | OOD position/yaw symmetry master contexts (200 locked contexts) — reserved |
| 20261216 | OOD context-bootstrap analysis RNG only; not a pose/demo seed |
| 20261217 | `three_cube_diagnostic_v1` (30 contexts): used for expert and all three frozen PPO policies; full learned towers 0/90 |
| 20261218 | three-cube recurrent pilot expert-demonstration contexts (400 attempted scenes) |
| 20261219 | three-cube recurrent pilot development contexts (40) |
| 20261220 | three-cube recurrent BC/DAgger pilot locked test contexts (100), used; final 0/100 |
| 20261221 / 20261222 / 20261223 | used three-cube recurrent DAgger correction contexts, rounds 1/2/3 (100 each) |
| 20261224 | recurrent pilot supervised split/shuffle RNG only; not a pose seed |
| 20261225 | clean recurrent BC 40-vs-80-epoch development contexts (40), used |
| 20261226 | clean recurrent BC 40-vs-80-epoch locked contexts (100), used; 74/100 vs 91/100 |

Next free pose/demo seed: 20261227 and above.

---

## 8. Chronology of experiments and results (with job IDs)

Journal sections in brackets.

**Pure PPO / curriculum (§4, §12–17)**
- Lift from original start, fixed cube (62724715, 62724748–50): wide lift 15/0/0%.
- Easy start lift (62724915) → ±1 cm (62724955–57), ±2 cm (62725058–60) lift: 50/50.
- Stacking: fixed (62725135–37), ±1 cm (62725490–92: 86/0/98%), ±2 cm overnight
  (62725537/38: 100/100%, seeds 0 and 2 kept), ±3 cm (62730753/54: 88/98%), ±4 cm
  (62732028/30: 52/82%; KL-threshold 62733307/08: 58/88%).
- At ±4 cm: entropy 0 (negative), 0.5 cm action step (negative, 36/46 vs 30/31 of 50),
  flatness-shaped reward (mixed, 62737746), longer training (62738758: 72→70%, 92→84%).
- Pure-PPO final models used as baselines:
  `runs/stack4cm_original_reward_continuation_seed0_20261117T182922465189Z` and
  `…seed2_20261117T182922465588Z` (job 62738758).

**Why ±4 cm was hard (§15, §20)** — measured with `scripts/blind_grasp.py`: going straight
down without any sideways correction still grasps cubes up to **1.5 cm off in Y** (finger
closing axis) and **3 cm in X**, because closing fingers centre the cube. So ±1–3 cm never
required precise centring; ±4 cm does. The reward pays ~0.008/step for centring vs ≥0.167
for any grasp. Pure-PPO failures closed 10–13 mm off-centre (successes 2–3 mm).

**Imitation only (§18–19)** — 200 expert demos (62740340, 20,958 transitions), BC students
62740395: **1/50, 6/50, 6/50**. Centring < 1 mm, but the cube is lost mid-carry; students lift
2–6 steps after closing (expert: always 8). Gripper snapping (62741516: 13→17/150, no clear
effect) and an input-spread floor (62741645: 13→2/150, worse) were tested and rejected.

**PPO from imitation, ±4 cm (§21–22)** — 62741759 (seeds 0/1/2, 1,024,000 steps each,
no curriculum): development 74/98/96%. **Untouched 200-pose test (62742200,
`stack_test_4cm_v1`)**: 72.5% / 95% / 96% (pooled 87.8%) vs pure PPO 69% / 83% (76%);
|Y| > 3 cm: 84% vs 53%; 0 poses unsolved by all three new seeds (17 for pure PPO). Seeds 1/2
beat both pure-PPO policies (p < 1e-4). Zero-shot wide: 48% vs 30%.

**Videos (62743416)** — `results/videos-62743416/`: `pure_ppo_s2.mp4` (fails 3/3),
`ppo_from_imitation_s2.mp4` (stacks 3/3, 75–91 steps), `imitation_only_s2.mp4` (fails), on
3 far-offset poses from the 4 cm test (`project-files/evaluation/demo_video_poses_v1.json`,
visualisation only).

**Wide range X ±5 / Y ±10 cm, fixed target (§23)** — pipeline 62743130 (400 demos,
396 usable) → 62743131 (BC) → 62743132 (PPO from imitation, 2,048,000 each) → test
62743133 on `stack_test_wide_v1`: **99.5% / 99.5% / 98.5%** (595/600; expert 99%).
Zero-shot baselines: ±4 cm method-3 models 39/47/63%, pure PPO 28/38.5%.

**Both cubes random (§24)** — movable X ±5 / Y ±10, target X ±4 / Y ±10 cm around
(0.08, 0.50), ≥ 10 cm apart, zero yaw. Pipeline 62745593 (600 demos, 594 usable) →
62745594 (BC: 24/32/10% on dev) → 62745595 (PPO from imitation, 3,072,000 each) → test
62745596 on `stack_test_both_v1`: **0% / 99% / 5.5%**. Wide fixed-target models: 0%
(they never saw the target move). Not a success by the pre-declared rule (≥ 2/3 seeds ≥ 80%).

**Diagnosis (§24.2)** — in *every* method-3 run, success falls to ~0% within the first
50–100k steps after the 20k-step critic warm-up, while the critic is still poor (explained
variance 0.0–0.35). PPO then has to rediscover placing/releasing from a "grasp-lift-hold"
optimum (return ≈ −130). Recovery took 0.6–0.85M (±4 cm), 0.7–1.25M (wide), 1.95M to > 3M
(both random). Both-random seeds 0 and 2 were carrying the cube onto the target (stage 3
up to 38% of steps) but not yet releasing when training ended. Same failure mode as
reported by PIRLNav (CVPR 2023).

---

## 9. Current state and pending work (updated 2026-12-01)

1. **Seed-2 continuation completed (jobs 62901553/62901554):** final development 48/50 (96%), final locked paired test 175/200 (87.5%) versus 1/200 for its preserved baseline. It first reached 80% development success at 3,772,416 total steps and finished at 5,120,000. Both declared thresholds passed for one extended-training seed. Do not present this as equal-budget evidence or as a three-seed result; retain the prior 3.072M-per-seed three-seed results separately. See `agent-tasks/handoffs/RESEARCH_JOURNAL.md` J-008 and `agent-tasks/handoffs/LIVE_STATE.MD`.
2. **Matched yaw comparison completed (jobs 62909311–62909319):** random-yaw PPO scored 0/200 for all three seeds versus 23%, 45.5%, and 17.5% for zero-yaw PPO. The declared viability/stability criteria failed. Preserve the negative finding; see `docs/both-random-yaw-comparison.md` and journal J-010/J-013.
3. **Sustained-BC comparison completed (jobs 63006616/63006617; archive commit cf52d62):** locked-test successes were 198/200, 192/200, and 176/200 (99%, 96%, 88%) versus 0/200 matched decay controls. All primary criteria and the two-of-three late stability rule passed. Early collapse still occurred near 250k steps; first >=80% development recovery was approximately 1.40M/1.80M/3.00M. See `docs/sustained-bc-comparison.md` and journal J-025/J-026. Curve timestamps were corrected to the absolute 50k callback schedule.
4. **Actor LR ramp-400 comparison completed (jobs 63025329/63025330; archive commit 8c3bae5):** 100-ramp controls scored 190/200, 193/200, 178/200 (561/600; 93.5%); 400-ramp treatments scored 194/200, 198/200, 196/200 (588/600; 98%). Stability and final retention passed; initial-collapse reduction and faster recovery failed. Combined preregistered adoption is not supported. See `docs/actor-lr-handover-comparison.md` and journal J-030.
5. **Next study implementation:** `docs/ood-generalization-expansion.md` and `project-files/scripts/ood_generalization.py` implement the 1.5x position OOD evaluation, separate yaw symmetry/representation stress, and combined condition. Seeds 20261214/15 remain reserved; sets are not yet generated on VSC. The implementation covers all six final policies, expert gating, provenance, episode-level terminal predicates, analysis, tests and VSC commands. No jobs have been submitted.
6. Do not select or tune checkpoints using the locked actor-ramp test. For any future OOD work, generate and commit its fresh derived sets before evaluation, rehash the existing artifacts read-only, and use only development data for any later decisions.
7. Remaining research scope includes robot start-pose variation, physical parameter variation, pure-PPO direct-vs-curriculum and sparse-vs-shaped comparisons, and the multi-block tower objective. The teacher presentation is still wanted; `docs/presentation-outline.md` remains an old draft.
7. Current branch is `improving`; do not work on or push to `main`. Pull `origin/improving` on VSC before running jobs or archiving results.

---
## 10. Known pitfalls (read before running anything)

- **VSC terminal folder:** commands fail with "No such file" when run from `~`;
  `cd $VSC_DATA/deep_learning/project`.
- **Placeholders:** never paste `<JOB>`/`<TEST>` literally into bash (`<` is a redirection).
- **Videos:** `*.mp4` is git-ignored except `results/videos-*/*.mp4`.
- **git add with an ignored path aborts the whole add**, and the following commit says
  "pathspec did not match"; check `git check-ignore -v`.
- **Line endings:** `.gitattributes` forces LF for `.py/.yaml/.json/.sh/.slurm`; Windows
  warnings about CRLF are harmless. Shell scripts must stay LF for VSC.
- **Pose sets:** generate with `make_eval_set.py` and a new seed; it refuses to overwrite.
  Seeds are deterministic — reusing a seed with a different range gives scaled copies of
  an old set (happened once with 20261118; caught and regenerated).
- **Normalizer:** inputs that are constant in the training data (e.g. target position when
  the target never moves, cube orientation with zero yaw) get a tiny std, so any change
  later is blown up to the ±10 clip. Models trained with a fixed target therefore fail
  completely when the target moves; models trained without yaw will be fragile to yaw.
  Retrain with variation rather than patching the statistics (the std-floor patch made BC
  worse, §19.10).
- **Failure-cost cap:** a failure costs at most 100, so early in an episode deliberately
  losing the cube is cheaper than playing on; not exploited in practice (0–2 failures per
  50 episodes) but worth fixing (penalty = remaining steps) before much longer training.
- **evaluate_final_test.py band labels** were wrong before commit 449ca58 (last band said
  3–4 cm but covered 3–10 cm on wide sets); counts were correct.
- **SB3 version:** `train_ppo_from_bc.py` refuses SB3 ≠ 2.4.1 because it copies `PPO.train`.
- **Inference checkpoints:** under pinned SB3 2.4.1, `ActorCriticPolicy.__init__` does not accept
  `device`; resolve the target with SB3 `get_device`, construct the policy without that kwarg,
  move it with `.to(device)`, and strictly restore only `params['policy']`. Do not use
  `PPO.load` for inference of PPO-from-BC runs: it restores optimizer groups that differ from
  the default optimizer. Keep the saved `VecNormalize` statistics frozen and verify the
  checkpoint's deterministic actions.
- **Yaw-diagnostic runtime:** VSC jobs 62999272 and 63002611 failed on inference loading, not
  on policy performance. The corrected loader and full diagnostic path passed a local
  end-to-end miniature using generated SB3 2.4.1 BC/PPO archives, the scripted expert, frozen
  normalization, and summary validation. These fixtures are engineering tests, not experiment
  results. Run `python project-files/scripts/check_diagnostic_runtime.py` and the full
  `python -m unittest discover -s project-files/tests -v` gate before a future diagnostic.
- **SLURM retrieval / Flatpak host errors:** `user env retrieval failed requeued held` is
  outside the batch script when it occurs before launch. Submit from a clean subshell with
  `unset SLURM_GET_USER_ENV SLURM_EXPORT_ENV` and `sbatch --export=ALL`; this is a mitigation,
  not a confirmed root cause. No local record identifies the separate Flatpak/libmount error;
  do not conflate it with Python/SB3 failures or infer a fix without its exact stderr and
  host library details.
- **Local Python:** use `.venv-aloha\Scripts\python.exe`; `python -I` ignores
  `PYTHONIOENCODING`, so for UTF-8 output call `sys.stdout.reconfigure(encoding='utf-8')`.
- **Expert gate:** the collector stops if usable expert episodes fall below
  `--min-success-rate` (1.0 for ±4 cm, 0.98 wide, 0.95 both-random); failed episodes stay
  in the corpus and are excluded from fitting only with `--drop-failed-demos`.

---

## 11. How to continue sensibly

1. Read `agent-tasks/handoffs/LIVE_STATE.MD` and the latest journal entries J-030/J-031.
2. The actor LR ramp-400 comparison is complete and its combined preregistered adoption
   criterion was not supported. Preserve both that conclusion and the 98% treatment result;
   do not resubmit it or alter its historical criteria.
3. The OOD evaluation implementation is committed in `project-files/scripts/ood_generalization.py`,
   `project-files/scripts/validate_ood_generalization.py`, and `evaluate-ood-generalization.slurm`.
   Seeds 20261214/15 remain reserved; sets have not been generated on VSC. Do not schedule
   anything unless the user explicitly asks.
4. On VSC, use the exact Bash preparation, commit, preflight, development-gate, and locked
   evaluation sequence in `docs/ood-generalization-expansion.md`. The locked evaluator
   requires development expert feasibility >=90% in both expanded-position conditions.
5. Keep every experiment single-factor, predeclared, and recorded with jobs, wall times,
   hashes, per-seed outcomes, uncertainty, negative findings and limitations.
6. Work on `improving`; do not push to `main`. Pull the branch on VSC before running jobs
   or archiving results.
