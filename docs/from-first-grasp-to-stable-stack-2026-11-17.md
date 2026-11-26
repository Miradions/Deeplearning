# From First Grasp to Stable Stack
## Experiment journal, failure analysis and project handover

**Project:** PPO block stacking with Gym-ALOHA, MuJoCo and VSC wICE  
**Status date:** 17 November 2026, including completed behavior-cloning baseline 62740395
**Repository:** https://github.com/Miradions/Deeplearning — historical branch `lito` (2026-11-17); current working branch is `improving`
**Local workspace:** `C:\Deeplearning`  
**VSC workspace:** `/data/leuven/394/vsc39402/deep_learning/project`  
**Prepared from:** the conversation, pasted VSC logs, repository code and the attached *Deep Learning Project — Goals, Gaps and Action Plan* (16 November 2026).

This is a consolidated record, not a transcript or a claim that every course requirement is complete. Logged results are separated from visual observations and hypotheses. Missing results are explicitly marked. The attached plan is a team working document summarizing course expectations, not an independently verified copy of the professor's original rubric. It is a source of context, not authorization to perform every action listed in it.

> **Code-level review added (17 November 2026):** [Section 12](#12-code-level-review-likely-causes-and-proposed-fixes) gives likely causes for the open problems in sections 5 and 7, a quick check for each and proposed fixes. They are hypotheses until the checks are run. Nothing in section 12 has been run on VSC yet, and no project code has been changed.

> **Latest result (2026-11-18, wide range):** [Section 23.1](#231-result-wide-trained-ppo-from-imitation-stacks-985995-on-untouched-wide-poses-measured): trained at X ±5 / Y ±10 cm, PPO from imitation stacks **99.5% / 99.5% / 98.5%** on 200 untouched wide poses (pure-PPO ±4 cm models: 28% / 38.5%). Zero yaw and the easy start pose still apply.
>
> **Latest result (2026-11-18):** [Section 22.1](#221-result-ppo-from-imitation-beats-pure-ppo-on-untouched-poses-measured): PPO initialised from imitation with a decaying imitation loss scores **72.5% / 95% / 96%** on an untouched 200-pose ±4 cm test (pooled 87.8%) vs **69% / 83%** for pure PPO (pooled 76%), and 48% vs 30% zero-shot on the wide position set. Sections 19–21 explain why (gripper self-centring hid imprecision up to ±3 cm; imitation centres, PPO holds).
>
> **Latest evidence and plan:** [Section 18](#18-vsc-behavior-cloning-baseline-expert-success-did-not-transfer-to-the-students) records the completed demonstration collection and fresh three-seed behavior-cloning baseline. Section 17 contains the preceding longer-PPO attempt; section 16 contains flatness and HPC results. Earlier sections are preserved as the historical review and investigation record. The coach meeting was **cancelled**, as reported by the user; no next action depends on that meeting.

## 1. Current position in one page

We have a functioning simulation, reproducible PPO training on VSC, validated scripted stacking and learned stacking policies. The most successful policies stack across small position variations with a fixed top-down gripper orientation. They do not yet generalize reliably to the original broad position-and-rotation validation distribution.

**Strongest observed milestones:**

- VSC environment checks passed, including action accumulation, detector checks, reward ordering and Gymnasium/SB3 interfaces.
- The scripted expert stacked successfully in 20/20 randomized episodes; its recorded branch was `placed` in all 20, `dropped` in zero.
- All three easier-start lifting seeds succeeded on the nominal pose.
- All three lifted successfully on 50/50 poses within ±1 cm and subsequently on 50/50 within ±2 cm.
- Fixed-position learned stacking appeared in seed 2 and was visually confirmed: grasp, lift, carry, place, release and retreat.
- At ±1 cm, final stacking success was 86%, 0%, 98% for seeds 0, 1, 2 respectively.
- Selected seeds 0 and 2 subsequently achieved 50/50 stacking success each at ±2 cm after longer training.
- At ±3 cm, final success was 88% and 98%; best checkpoints reached 90% and 98%.
- At ±4 cm, the strongest reported validation scores across the original and KL-threshold runs are 66% for seed 0 and 94% for seed 2. These are checkpoint-selection validation scores, not untouched test results.
- The best ±3 cm policies scored 1/20 and 4/20 on the wide combined validation set. Earlier ±2 cm final policies scored 0/20 each. Checkpoint selection differs, so this is not a clean causal comparison.

**Current activity:** demonstration collection **62740340** completed with **200/200 successful placed stacks and 20,958 collection interactions**. Fresh behavior-cloning students **62740395**, seeds 0/1/2, completed 40 epochs each but succeeded on only **1/50, 6/50 and 6/50** development poses, despite low held-out action MSE and 100% grasp rates. Behavior cloning alone is therefore inadequate under this tested setup. Next inspect full student trajectories and teacher deviations/phase transitions; do not automatically add PPO, more epochs or a wider range. The demonstration-assisted method remains separate from the preserved pure-PPO results. A100 comparison **62738661** remains unknown beyond its last reported pending state. See section 18.

**Immediate blockers:** unreliable placement/release at ±4 cm, uneven results across seeds, unstable or inefficient PPO updates, weak broad-position generalization, no trained rotation curriculum, and an incomplete evaluation/reporting and controlled-comparison package.

## 2. Goal, scope and course context

### Finished baseline versus aspirational target

The baseline is one simulated ALOHA arm lifting one movable red cube and placing it on one stationary blue cube, releasing it and leaving a stable stack. A successful scripted controller alone does not satisfy learned control; PPO must produce the actions.

The project originally pitched construction under wind and rain. It was narrowed to contact-rich robotic manipulation. This scope change needs an explicit explanation to the coach. The plan prioritizes a finished, honestly analyzed baseline over incomplete multi-cube or weather extensions.

The existing wide-validation target is **±5 cm X, ±10 cm Y and approximately ±45° cube yaw**. This is a project evaluation target, not a verified professor-mandated numeric threshold. Mass/friction changes, external pushes and more cubes are later extensions.

### Course expectations reported in the attached plan

| Item | Current evidence | Remaining work |
|---|---|---|
| PyTorch implementation | SB3 PPO uses PyTorch; VSC PyTorch 2.1.2 verified | Explain model, objective and design choices |
| Model training on the supercomputer | Numerous real SLURM training jobs on wICE | Summarize allocations, throughput and actual credit/resource use |
| Substantially beyond the labs | Custom state-based robotics task, detector validation, IK, rewards, curriculum | Demonstrate understanding and substantiate contribution |
| Correctness | Environment checks, scripted placement, matching model/normalizer pairs | Continue failure analysis; avoid overstating broad robustness |
| Mastery | Per-term logs, failed experiments, video analysis | Prepare coach explanation and defensible comparisons |
| Ambition | Contact-rich manipulation and generalization | Ambition alone does not establish completion |
| Novelty | Custom environment/control/reward/evaluation work | Distinguish original engineering from standard PPO and upstream assets |
| Multiple seeds | Original runs used seeds 0, 1, 2 | Later curriculum selected 0 and 2; report selection and seed-1 failure |
| Sparse vs shaped, equal budget | Configurations exist | Actual controlled experiment still pending |
| Direct vs curriculum, equal budget | Methodology documented | Actual controlled experiment still pending |
| Learning curves and uncertainty | CSV logs and plotting tools exist | Consolidate stage histories and produce figures |
| Untouched final test | Not established in this conversation | Reserve a new distribution/sample before final claims |

The plan says other-course results must not be reused. This conversation does not establish an independent audit of that requirement.

### Deliverables and dates from the plan

| Deliverable | Date | Status known here |
|---|---|---|
| One-page proposal | 16 October 2026 | Reported submitted in plan |
| Intermediary update | 13 November 2026 | Reported submitted in plan |
| Coach discussion | **18 November 2026** | Prepare evidence and focused questions now |
| Practical poster printing target | **11 December 2026** | Plan recommendation for lead time |
| Poster submission, A1 | **15 December 2026** | Pending |
| Poster session | **16 December 2026** | Pending; record feedback |
| Report and rebuttal, max five pages | **4 January 2027** | Pending; explicitly address poster feedback |

These dates and requirements come from the supplied team plan; confirm against official course materials when preparing final submissions.

## 3. What the robot and learning system actually do

- **Simulator:** MuJoCo through Gym-ALOHA, with custom state-based stacking environment.
- **Learning:** Stable-Baselines3 PPO, MLP `[64, 64]`, PyTorch.
- **Observation:** 51 simulator-state values; this is not camera-only learning.
- **Action:** four continuous values: XYZ end-effector increments and gripper opening. Environment-provided top-down IK converts motion to arm targets. PPO is not learning inverse kinematics from scratch.
- **Other arm:** remains in the model and is held; this is not dual-arm cooperation.
- **Control constraints:** accumulated targets, joint/workspace limits and command lead limits.
- **Normalization:** observation normalization; evaluation freezes statistics. Rewards remain unnormalized by default.
- **Training workers:** four subprocess environments, one Torch thread, CPU device.
- **Default PPO:** learning rate 0.0003; rollout 512 steps per worker; batch 256; ten epochs; gamma 0.99; GAE 0.95; clip 0.2; entropy coefficient 0.01.
- **Lift episode limit:** 150 control steps; **stack:** 300. These are simulation steps, not minutes.
- **Success:** lift requires grasp, sufficient height and sustained holding; stack requires support, release, alignment, low motion, acceptable tilt and settling. Stack success is stage 4; lift success is stage 2.
- **Reward:** staged reach/grasp/lift/align/stability score mapped to a per-step cost. The exact state-dependent implementation is in `project-files/environments/rewards.py`.

### Workspace is not training variation

| Quantity | Meaning |
|---|---|
| Commanded gripper workspace | X 0–0.32 m, Y 0.32–0.68 m, Z 0.018–0.25 m |
| Nominal cube center | `(0.20, 0.50, 0.02)` m |
| Original ready pinch position | `(0.14, 0.50, 0.18)` m |
| Easier ready pinch position used in successful curriculum | `(0.20, 0.50, 0.08)` m |
| ±3 cm training | Cube X 17–23 cm, Y 47–53 cm; a 6×6 cm region |
| ±4 cm training | Cube X 16–24 cm, Y 46–54 cm; an 8×8 cm region |
| Broad validation | X half-range 5 cm, Y half-range 10 cm; yaw half-range 0.785 rad |

These workspace bounds are configured limits, **not a measurement of the arm's maximum physical reach or a guarantee that every point is reachable with the required orientation**. Failure at a reachable position can be a policy-generalization failure. Near the broad distribution's left side, cube positions can also approach the target; geometry and valid spawn separation should be audited rather than assumed harmless.

## 4. Experiment ledger

All scores below describe the stated distribution and checkpoint. A seed is a reproducible random-run label; seed **0** is not a zero score. A 0% result means no evaluated episode met the full success condition.

| Stage / jobs | Budget and setup | Observed result |
|---|---|---|
| Smoke `62724701_0` | 256 transitions | COMPLETED 0:0, 33 s job; pipeline artifacts saved; 0% expected |
| Environment/scripted checks `62724712` | 20 scripted episodes with X ±5 cm, Y ±10 cm, yaw ±0.785 | All checks pass; 20/20 placed, zero dropped; 18 s |
| Original lift `62724715`, seeds 0/1/2 | 512,000 each, original ready pose, fixed cube training | Final wide lift 15%/0%/0%; nominal success only seed 0. Seed-0 best wide score 20% at 350k |
| Extended original lift `62724748_0`, `62724749_1`, `62724750_2` | +1,536,000 each; total 2,048,000 per seed | Final wide lift 15%/0%/0%; no resolution. Durations 23:49, 18:01, 19:34 |
| Entropy-zero lift `62724850`, all three seeds | Fresh 512,000 each, entropy 0 | Final wide and nominal lift success 0% for all. Disabling entropy alone did not solve acquisition |
| Easier-start lift `62724915`, all three seeds | Fresh 512,000 each, pinch `(0.20,0.50,0.08)` | Nominal lift success all three; wide lift 0/20 all three; recent training success 99–100% |
| ±1 cm lift `62724955_0`, `62724956_1`, `62724957_2` | Transfer, +512,000 each | Nominal success all; wide 0/20 all. Separate small-set evaluation `62725025`: 50/50 each |
| ±2 cm lift `62725058_0`, `62725059_1`, `62725060_2` | Transfer final snapshots, +512,000 each | All 50/50 on ±2 cm validation; about 18.8–21 steps to lift |
| Fixed stack `62725135_0`, `62725136_1`, `62725137_2` | Transfer lift, +1,024,000 each | Nominal stages 3/3/4; full success only seed 2; wide 0/20 all |
| Small-set stack evaluation `62725174` | 50 ±1 cm poses, final policies | 0%, 0%, 70% for seeds 0/1/2; all grasp 100% |
| ±1 cm stack `62725490_0`, `62725491_1`, `62725492_2` | Transfer final snapshots, +1,024,000 each | Final 43/50 (86%), 0/50, 49/50 (98%); nominal fail only seed 1 |
| Overnight ±2 cm stack `62725537_0`, `62725538_2` | Selected seeds, transfer final snapshots, +4,096,000 each | Both final 50/50, zero failures; nominal success. Mean steps 32.8/31.4. Job duration 52:54/46:03 |
| Wide overnight evaluation `62730144` | 20 original combined poses, final policies | Both 0/20; grasp 25%/35%; one failure each |
| Position/rotation isolation `62730508` | 50 poses per condition, final overnight policies | Position only: 10%/10%. Rotation only: 44%/54% |
| ±3 cm stack `62730753_0`, `62730754_2` | Transfer final snapshots, +1,024,000 each | Final 88%/98%; best 90% at 550k / 98% at 1,024k |
| Wide ±3 cm evaluation `62731905` | Best checkpoints on original combined 20 poses | 5%/20%, i.e. 1/20 and 4/20; grasp 25%/35% |
| ±4 cm stack `62732028_0`, `62732030_2` | Transfer best ±3 cm, +1,024,000 each | Final 52%/82%; best 60% at 200k / 94% at 850k; final KL 0.29/2.39 |
| ±4 cm KL-threshold `62733307_0`, `62733308_2` | Transfer best ±4 cm, +1,024,000 each; target KL 0.02 | Final 58%/88%; best 66% at 900k / 92% at 800k; final KL ~0.015/~0.0115 |
| Diagnostic video `62734182_0` | Best KL-threshold seed 0, first ten saved ±4 cm poses | Completed 0:0 in 1:15; 6/10 successes; failures visually inspected (see 13.1) |

The isolated position set used ±5 cm X and ±10 cm Y, no yaw. The rotation-only set used nominal XY with ±0.785 rad yaw. They contain different samples from the original combined set; exact percentage differences are descriptive, not a paired causal estimate.

### Budget accounting cautions

- `total_timesteps` is aggregate transitions across workers, not steps per worker.
- `--resume` adds a budget and restores optimizer/counter; the original lift extension reached 2,048,000 total.
- `--init-from` transfers weights and normalization, creates a new optimizer and restarts the run counter. A later model showing 1,024,000 or 4,096,000 saved steps does **not** include all ancestor interactions.
- Transfer normally picks `best_model.zip` when it exists. Several stages deliberately used final-only snapshot directories to select the final policy instead.
- Ancestors may themselves be best checkpoints before the end of a source run. Report both full experiment compute and the precise selected-checkpoint lineage; do not infer exact ancestor interactions by summing requested budgets alone.
- The successful selected-seed route includes easier-start lift, small-jitter lift stages and multiple stacking stages. It is much more expensive than its final run's counter suggests.
- The longer original-lift failures, entropy-zero experiments and seed-1 failures are part of the research record and compute expenditure even when they are not ancestors of the selected policies.

## 5. Video and diagnostic findings

### Failed entropy-zero lift

Video initially suggested premature closing and pressing the cube. Numerical diagnostics refined that interpretation: both pads did contact the cube, the detector often reported grasp, but the policy continued commanding strongly downward motion (typically Z action −1). Cube height stayed near or below the resting height. Grasp detection should not be declared wrong solely from the video.

The scripted comparison opened before descent, closed around the cube, switched to upward motion and reached about 7.8 cm lift height with success at step 47. This supports a failed grasp-to-lift transition in that policy, but does not by itself establish the reward or optimizer as the cause.

### Learned fixed-position stack

`diagnostics/stack-seed2.mp4` was retrieved and inspected locally. It visibly shows grasp, lift, carry, placement, opening and withdrawal. The red cube remains on the blue cube through the short clip; logged success additionally checks the configured settling interval. This is one trajectory, not evidence of arbitrary long-term stability.

### Wide failure videos

`diagnostics/wide-failures-seed0.mp4` and `diagnostics/wide-failures-seed2.mp4` each contain the first three original wide-validation episodes (300 steps each). Observations from extracted frames:

| Episode | Seed 0 | Seed 2 |
|---|---|---|
| 1 | Carries cube toward target; leaves it visibly tilted | Attempts placement; cube falls away |
| 2 | Knocks cube sideways and does not recover | Cube ends near target but offset, not a successful stack |
| 3 | Repeatedly misses displaced cube | Tips/pushes cube and fails to recover |

These explain examples, not all 40 failed evaluation episodes. The hypotheses are weak position/rotation generalization, poor grasp alignment, placement sensitivity and poor recovery. The separate evaluations indicate broad position variation is the larger measured weakness at that stage. Rotation remains a separate real weakness.

### Current ±4 cm investigation

Seed 0 is the weaker policy. Latest best validation is 66%; final is 58%. The current export uses **best**, not final, with the run's saved ±4 cm set. The exported ten-episode subset succeeded in episodes 0, 1, 6, 7, 8 and 9. Episode 2 tipped/pushed the cube away after contact (maximum recorded stage 1). Episodes 3 and 4 reached lift stage 2 but visibly carried a tilted cube and left it tilted on the target. Episode 5 briefly moved/tossed the cube upward, yet never registered a valid grasp (maximum stage 0), then failed to recover. Visual motion is not proof of detector-qualified grasp. These examples implicate grasp quality, maintaining orientation through transport, placement and recovery, not just failure to open the gripper. Confirm contact/tilt trajectories before deciding on a reward or action-interface change. Do not relax success criteria to accept the tilted stacks.

## 6. Errors encountered and how they were handled

| Error / misunderstanding | What happened | Fix / present lesson |
|---|---|---|
| Where to run commands | User initially had tunnel server output open in browser | Use VS Code → Terminal → New Terminal in the remote project; leave tunnel process alone |
| VSC environment missing | `.venv-aloha` did not exist on remote account | Load compatible modules; create Linux venv with system site packages; activate; install VSC requirements |
| Waiting during setup | Submodule finished but command block had not returned a prompt | Wait for command completion and `$`; PyTorch subsequently printed 2.1.2 |
| Different account/path | Historical docs used vsc39425; actual user is vsc39402 | Use current `pwd` and actual project path, not old hard-coded account paths |
| pip conflict output | Installation mentioned module-provided protobuf/grpc/tensorboard conflicts; immediate `pip check` passed | Training imports and smoke job worked. Record environment; do not call the warning proof of a runtime fault or proof of full compatibility |
| Nested `srun` waited | Requested four cores inside an existing one-core tunnel allocation | Interrupt waiting step, use separate `sbatch` allocation |
| Module load failed in `--wrap` | Job 62724709 could not load PyTorch in its shell environment | Use `#!/bin/bash -l` script matching the successful launcher; 62724712 passed |
| Reused launcher shifts `$1` | Video command referenced `$1` after launcher consumed it as `config_path` | Use `"$config_path"`; failed attempts 62724869/62724872 did not produce valid diagnosis |
| First sed replacement ineffective | `$1` remained and triggered unbound variable | Recreate launcher tail explicitly, inspect last lines, then submit |
| Generator could not import NumPy | New terminal did not have modules/venv active; 2 cm set was not created | Cancel submitted dependent jobs 62725044/45/46; activate environment; generate set; resubmit as 62725058/59/60 |
| DISPLAY warning | Headless pose generation printed GLFW DISPLAY warning | Pose set still wrote successfully; headless jobs use OSMesa variables |
| MP4 ignored by Git | `git add` refused diagnostic video | `git add -f` for the explicitly intended MP4; do not force-add venv or all checkpoints |
| Git identity notice | VSC inferred committer identity | Commit and push succeeded; notice does not invalidate artifacts. Use proper identity for future work if needed |
| Local fetch denied | Local `.git/FETCH_HEAD` was protected | Approved tool escalation fetched requested branch/video; no user data was deleted |
| PDF reader unavailable | Initial environment lacked PDF parser and network install failed | Later installed reader in ignored local folder with approved access, then read PDF. Early status answers had not checked its contents |
| Viewer selected wrong pose set | First 'wide' export used the saved ±2 cm set; all six episodes succeeded | Added/tested/pushed `watch_policy.py --eval-set`; export explicitly names original set and prints path |
| Missing script file | User pasted pull and submission without file-creation block | Provide complete heredoc block; create script before sbatch |
| Duplicate/corrupted paste | Two jobs got run path with duplicated text or trailing `z` | Both failed before evaluation; recreate in guarded subshell, check config/model files; job 62734182 uses checked path |
| Interactive queue limit | `QOSMaxNodePerUserLimit` with tunnel active | Cancel only pending evaluation 62731876; submit to batch as 62731905; keep editor allocation |
| Batch pending | Replacement job waited briefly before scheduling | Read `squeue` reason; it subsequently ran. Pending is not a code failure |
| Logs absent while pending | `tail` reported missing output/error files | Files appear after start; check status first; don't duplicate submissions |
| Early stopping messages | Target-KL guard ended optimization epochs | Expected optimizer behavior, not SLURM job termination or a failed run |
| 20 episodes vs 20 minutes | Scripted test requested 20 episodes | Episode count is not wall time; the successful check finished in 18 s |
| Tunnel countdown confused with credits | User saw ~7 hours remaining and assumed free training quota | Tunnel lifetime, individual batch time limits and project credits are separate |

Assistant-generated command errors are part of this record: the initial nested-allocation suggestion, non-login wrap, shifted argument, wrong video pose source and abbreviated missing-file instructions all caused avoidable friction and were corrected. Future commands should be short, checked, complete and use explicit datasets/artifact paths.

The attached plan also documented earlier historical environment defects: reset-based action commands, sparse rewards, pinch-point/orientation errors, uncertain release geometry lookup and scripted fallback-drop branches. Current code and successful checks address those reported gaps; do not present the old PDF's 'no training code' status as current.

## 7. Current concerns and unresolved questions

### Learning and control

1. **Seed dependence:** seed 1 never achieved stacking in the observed final evaluations. Later improvements select only seeds 0 and 2; this is an exploratory success-selection pathway, not three-seed robustness. See [12.6](#126-checkpoint-selection-and-the-seed-1-lineage).
2. **Training-region dependence:** excellent small-region scores coexist with poor broad scores. Cube pose information exists in observations, but that does not guarantee the policy uses it robustly.
3. **Easier robot start:** successful results depend on a lower ready pose directly over the nominal cube. The original more distant start must be tested/trained separately before claiming full original-scope mastery.
4. **No rotation training yet:** yaw remained zero through the current curriculum; rotation-only evaluation is partially successful but insufficient. [12.2](#122-rotation-failure-is-probably-an-input-problem) explains why this may be mostly an input-normalization effect, with a check.
5. **No learned wrist yaw action:** actions are XYZ and opening with fixed top-down orientation. Whether this interface is adequate for broad cube-yaw variation is an open design question; the scripted expert's earlier randomized success is relevant evidence, not proof PPO will learn it efficiently. The expert never reads the cube orientation; see [12.2](#122-rotation-failure-is-probably-an-input-problem) before adding a yaw action.
6. **Recovery:** policies often do not recover after tipping, nudging or missing the cube.
7. **Large stochastic action spread:** logged std rose as high as ~4.9 in seed 2 at ±4 cm. This is a policy-distribution statistic, not direct gripper travel. Action clipping and sampled versus deterministic behavior need inspection before causal claims. Likely mechanism and check: [12.4](#124-action-noise-growth-and-kl-instability).
8. **KL behavior:** large approximate-KL estimates and high clipping fractions motivated a threshold. The threshold improved final update statistics but did not remove performance fluctuations. Final snapshots do not characterize the full update history. See [12.4](#124-action-noise-growth-and-kl-instability).
9. **Optimization under threshold:** frequent 'early stopping at step 0' and low update counts could mean little optimization is occurring after very early minibatches; investigate logs before simply tightening the threshold further. In SB3, 'step 0' is the epoch number: the stop happened inside the first of ten epochs, so at most 7 of the 80 planned minibatch updates ran for that rollout ([12.4](#124-action-noise-growth-and-kl-instability)).
10. **Detector validity:** retain strict support, release and tilt checks. Visually near-target or tilted cubes are not successful stacks. No evidence here authorizes relaxing the definition to improve percentages.

### Experimental design

- Fixed validation sets are repeatedly used for checkpoint selection and adaptive curriculum decisions. They are **not untouched final tests**.
- Success on 50 poses means 50 observed successes, not proven 100% probability across all possible poses.
- Best-checkpoint versus final-checkpoint comparisons must be labeled; harder distribution scores cannot be interpreted as regression without testing the same conditions.
- Additional training, optimizer restart, source checkpoint and configuration changes confound causal attribution to a KL threshold or curriculum stage.
- Position-only, rotation-only and combined evaluations use different finite samples. Report distributions and sample sizes.
- Source run configuration hashes, environment freeze, code revision and actual ancestor checkpoints need a consolidated manifest. Final-only snapshot directories keep config/model/normalizer but do not fully record lineage automatically.
- Some stage transitions chose 'best' using a distribution different from the intended easy-start competence. Earlier lift transfers may therefore have selected a checkpoint that was not the strongest nominal lift. This needs a provenance audit, not retrospective rewriting. The selection rule that causes this is confirmed in code; see [12.6](#126-checkpoint-selection-and-the-seed-1-lineage).
- The two successful overnight policies should not replace the failed third seed in a reported average. Controlled comparisons should restart/define a reproducible complete protocol for all declared seeds.
- Total interaction and compute budget must include curriculum pretraining and discarded exploratory experiments as appropriate to the claim.

### Engineering and delivery

- No measured 1/4/16-worker VSC scaling study has been supplied. PPO-reported fps and job duration are useful operational measurements, not a controlled environment-throughput benchmark.
- CPU-versus-GPU efficiency has not been established by a measured comparison; do not claim a definitive hardware conclusion from small-MLP intuition alone.
- Credits actually consumed have not been checked. Tunnel countdown is not the credit balance.
- Latest remote scripts, pose sets, models and results are not all in the local workspace or GitHub. Preserve VSC storage and deliberately export important artifacts.
- The README remains partly historical. Replace top-level claims with current evidence rather than making a reader reconcile old 'missing' sections with new implementation.
- Do not spend the entire remaining schedule on wider spawn ranges at the expense of controlled comparisons, coach discussion, poster and report.

## 8. Gradual route to the finished goal

| Stage | Purpose | Status / evidence gate |
|---|---|---|
| A. Correct simulation and detector | Establish solvability and valid metrics | Passed VSC environment and scripted tests |
| B. Lift from original start | Baseline exploration challenge | Only one original seed succeeded nominally; extended training did not resolve others |
| C. Easier-start lifting | Discover grasp-to-lift transition | All three nominal successes |
| D. ±1 then ±2 cm lift | Learn small positional generalization | 50/50 each seed at both reported stages |
| E. Fixed-position stacking | Add carry/place/release | Seed 2 success, seeds 0/1 incomplete |
| F. ±1 then ±2 cm stacking | Generalize locally | Seeds 0/2 strong; seed 1 unresolved |
| G. ±3 cm stacking | Broaden positions | Best 90%/98%; broad combined 5%/20% |
| H. ±4 cm stacking | Broaden further and stabilize training | Best observed 66%/94%; current video diagnosis |
| I. Close ±4 cm failure modes | Inspect grasp/placement/release/recovery; choose intervention from evidence | **Immediate next task**, no automatic increase |
| J. Broader positional ladder | Potentially ±5 cm, then extend Y toward ±10 cm | Only progress after adequate performance on current distribution; do not exceed geometry/workspace blindly |
| K. Orientation ladder | Gradually add yaw variation, monitor grasp and tilt failures | Not trained yet; separate difficulty from positional expansion |
| L. Original robot start | Move ready pose toward original setup or train varied approaches | Not completed |
| M. Independent evaluation | New untouched poses and conditions, multiple declared seeds | Pending; distinguish validation from test |
| N. Controlled methods comparison | Sparse/shaped, direct/curriculum, equal total interactions | Pending |
| O. Course completion | HPC study, plots, report/poster, explicit feedback response | Pending |

The broad positional/yaw target is an extension goal within the team plan. The minimum defensible deliverable is the working learned two-cube baseline plus honest analysis; do not promise every extension before evidence supports it.

Potential evidence-led interventions after the current video include a better placement/release curriculum, smaller learning rate, targeted optimizer analysis, or demonstration-based pretraining. None should be claimed necessary or implemented merely because it appears in this list. Demonstrations/behavior cloning would be a distinct method and must be disclosed. No demonstration-based learning has been used in the runs recorded here.

## 9. Immediate next actions

A reviewed order that runs quick checks before more training is in [12.9](#129-recommended-order).

1. Completed: job **62734182** and its diagnostic video were checked successfully.
2. Next: trace contact flags, gripper/cube relative pose, cube tilt and height on failed episodes 2?5 using the exact best checkpoint and saved pose set. Compare with a successful episode and the scripted expert; avoid classifying episode 5 as a valid grasp from video alone.
3. Preserve strongest model/normalizer pairs: seed 0 best KL-threshold 66%; seed 2 previous ±4 cm best 94%, as well as latest 92%. Do not overwrite any source run.
4. Consolidate lightweight results for all stages, including seed 1 and negative experiments, rather than only the two successful overnight paths.
5. Prepare coach summary: scope, actual learned actions, small-versus-wide results, diagnosis, planned comparison and questions.
6. Run the prepared VSC benchmark when allocated; report startup separately from simulation timing and compare 1/4/16 workers.
7. Define a reproducible comparison protocol before spending another large interaction budget.

### Coach questions worth asking

- Is the narrower robotic-manipulation scope acceptable relative to the original construction/weather proposal?
- Is end-effector action with internal IK an appropriate disclosed design choice?
- Which comparison should be prioritized: reward shaping, curriculum, or a demonstration-based fallback?
- What level of generalization and HPC evidence is expected for this project?
- How should negative seed outcomes and the exploratory curriculum search be presented within the report limit?

## 10. Operations and artifact map

### VSC software and launch conventions

```bash
module load PyTorch-bundle/2.1.2-foss-2023a-CUDA-12.1.1
module load Mesa/23.1.4-GCCcore-12.3.0
source .venv-aloha/bin/activate
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
```

Verified remote Python: 3.11.3; PyTorch: 2.1.2. Account used by launcher: `lp_deeplearning_gt_2026b`. Submit from project root. Use a login-shell SLURM script; shell/environment details matter.

`train.slurm` defaults to batch, four CPUs, one trainer with four simulation workers, two-hour maximum and seeds 0–2. A single array index chooses the corresponding seed. The launcher consumes its first argument into `config_path`; appended commands must use that variable rather than `$1`.

### Current diagnostic status commands

```bash
sacct -M wice -j 62734182 --format=JobID,State,Elapsed,ExitCode
tail -n 25 slurm-aloha-ppo-62734182_0.out
tail -n 20 slurm-aloha-ppo-62734182_0.err
```

Expected video: `best-4cm-validation.mp4` under the run identified by the `RUN_DIR=` line of `slurm-aloha-ppo-62733307_0.out`.

### What is stored in a run

- `config.yaml`, `metadata.json`, `eval_set.json`: configuration, provenance and copied validation set.
- `progress.csv`, monitor logs, TensorBoard events: training and episode measurements.
- `eval_log.csv`, `best_eval.json`: validation history and selected score.
- `best_model.zip` + `best_vecnormalize.pkl`: matching selected checkpoint pair.
- `final_model.zip` + `vecnormalize.pkl`: matching final pair.
- `checkpoints/`: periodic matching policy/statistics pairs.
- `summary.json`: status, interaction counts and elapsed time.
- Explicit extra evaluations and exported videos when requested.

Never use a model with unrelated normalization statistics. `watch_policy.py` and `evaluate.py` now support explicit `--eval-set`. Without it they use the saved run set; a filename containing 'wide' does not change the distribution. `--nominal` overrides pose choice to the nominal pose. `--best` selects best rather than final. Viewers refuse to overwrite existing video output.

### Runtime and persistence

`PENDING` means not allocated; inspect reason with `squeue`. `RUNNING` means executing. `COMPLETED` with exit `0:0` confirms job completion, not successful learning. `TIMEOUT` or `FAILED` require log inspection; useful periodic checkpoints may still exist.

Closing the PC or expiring/canceling the separately allocated VS Code tunnel does not by itself cancel separately submitted batch jobs. Individual job limits, resource/credit restrictions and cluster failures still apply. Batch training does not require leaving a browser terminal connected.

Tunnel allocation lifetime, per-job wall time and project credits are distinct. No evidence here establishes a seven-hour free-compute balance. A four-core job consumes a different amount of resources from a one-core tunnel; actual accounting must be checked on VSC.

### Git synchronization history and limits

| Commit reported | Content |
|---|---|
| `bdb5f50` | Initial latest project tools baseline |
| `05bc330` | Failed lift video |
| `afc24d5` | Policy-versus-scripted grasp diagnostic |
| `15e90cf` | Explicit evaluation-set option for evaluation |
| `07fb284` | Learned seed-2 stacking video |
| `b220b79` | VSC launchers, small evaluation sets and some stack-check logs |
| `e058c44` | Explicit evaluation-set option for video export |
| `4a56a52` | Wide failure videos |
| `c32dc97` | Overnight generalization metrics/configuration and evaluation sets |

`21ffe96` is the latest remote push reported by the user at this update; it adds the ?4 cm diagnostic video after `c32dc97`. Local fetch state may lag it. This document does not imply all subsequent remote files are synchronized.

Git ignores `runs/`, model archives, virtual environments, most training outputs and MP4 files. Explicitly force-added videos were pushed; other files remain on VSC unless deliberately exported. Some `stack-check-*.out` files were tracked because their names did not match the `slurm-*.out` ignore rule. Do not say all logs were excluded or all results were pushed.

Existing committed metrics location: `results/generalization-20261117/seed0` and `seed2` on `lito`, reported by the VSC push. It contains selected overnight generalization outputs, not the entire multi-stage research history.

Key code:

- `project-files/environments/stacking_env.py`: state, actions, contacts, success and episodes.
- `project-files/environments/rewards.py`: staged rewards.
- `project-files/environments/scripted_policy.py`: scripted expert.
- `project-files/agents/train_ppo.py`: training, transfer, resume and checkpoint selection.
- `project-files/agents/callbacks.py`: validation/checkpoint-selection logic.
- `project-files/agents/evaluate.py`: saved-policy evaluation, optional external pose set.
- `project-files/agents/watch_policy.py`: viewer/video, optional external pose set.
- `project-files/agents/diagnose_grasp.py`: nominal policy-versus-expert contact/action trace.
- `project-files/scripts/make_eval_set.py`: immutable named pose-set generation.
- `project-files/scripts/plot_results.py`: plotting/report tools; consolidate inputs before final reporting.
- `train.slurm`, `benchmark.slurm`: cluster training and planned scaling study.

### Evaluation sets used in this conversation

| File | Samples | Distribution |
|---|---:|---|
| `eval_set_v1.json` | 20 | X ±5 cm, Y ±10 cm, yaw ±0.785 rad; original wide validation |
| `lift_check_1cm_v1.json` | 50 | XY ±1 cm, zero yaw; used for lift and stack |
| `lift_check_2cm_v1.json` | 50 | XY ±2 cm, zero yaw; used for lift and stack |
| `position_only_v1.json` | 50 | X ±5 cm, Y ±10 cm, zero yaw |
| `rotation_only_v1.json` | 50 | Nominal XY, yaw ±0.785 rad |
| `stack_check_3cm_v1.json` | 50 | XY ±3 cm, zero yaw |
| `stack_check_4cm_v1.json` | 50 | XY ±4 cm, zero yaw |

New pose-set generation refuses to overwrite an existing name. A 'lift' filename contains geometry/poses and is not itself a lift-only task definition; the run configuration determines the task. Pose files are validation assets used adaptively here, not final tests.

## 11. Claims we can and cannot make today

**Supported:** a custom state-based ALOHA stacking task works on VSC; a scripted expert places cubes; PPO learned the full stack with disclosed IK assistance and easier starting conditions; selected policies are strong on small position distributions; widening positions and adding unseen rotations expose substantial failures; checkpoint quality fluctuates; the current diagnostic is intended to explain remaining ±4 cm failures.

**Not supported:** universal 100% stacking, robust three-seed convergence, camera-only control, learned IK, full dual-arm control, reaching every point in the configured workspace, broad ±10 cm generalization, robustness to physical parameter changes, superiority over sparse rewards or direct training, optimal hyperparameters, a measured GPU speed advantage/disadvantage, known compute-credit consumption, or completion of every professor requirement.

The project now has a real learned-control milestone and useful negative results. The immediate need is to turn that evidence into an explained, reproducible experiment package while resolving the current placement/generalization bottlenecks.

## 12. Code-level review: likely causes and proposed fixes

*Added 17 November 2026 after reading the repository code (branch `lito` up to `c32dc97`), the pushed results in `results/generalization-20261117/` and this journal. No project code has been changed and nothing here has been run on VSC yet. The two check scripts in 12.10 were tested locally on a smoke run only.*

Each item separates what is **confirmed in the code** from what is a **hypothesis**, gives a **check** that takes minutes, and proposes a **fix**. Run the check before applying the fix. Several fixes change the method and must be reported as such.

### 12.1 Overview

| # | Symptom in this journal | Most likely cause | Status | Fix in short |
|---|---|---|---|---|
| 1 | Rotation-only 44%/54% although the scripted expert handles ±45° | Unseen cube-orientation inputs are blown up to the ±10 clip by observation normalization | Mechanism confirmed in code; size of effect not yet measured | Hide-the-orientation test; reset normalization statistics when yaw training starts |
| 2 | Slow adaptation to wider ranges | Normalization statistics never forget earlier narrow stages | Confirmed in code | Cap the statistics count after transfer, or use fixed scaling |
| 3 | Std up to ~4.9, KL 0.29/2.39, early stopping at epoch 0 | Entropy bonus plus clipped Gaussian lets σ grow on some action dimensions while others stay small; σ is inherited through every transfer | Mechanism confirmed in code; per-dimension values not yet checked | No entropy bonus for fine-tuning, clamp σ after transfer, lower learning rate, larger rollouts |
| 4 | Fixed-stack seeds 0/1 end in stage 3; seed 1 0/50 at ±1 cm; ±4 cm release failures | Stage 3 pays for opening even while the hand still touches or presses the cube; moving away is not rewarded | Hypothesis consistent with the reward code | Automatic failure labels first; reweight stage-3 reward only if confirmed |
| 5 | Seed 1 never recovers; unclear lineage | Early "best" checkpoints were chosen on the wide set where every check scored 0%, i.e. by mean return alone | Selection rule confirmed in code; link to seed 1 unverified | Select on the stage's own range; transfer `final`; rerun all seeds under one protocol |
| 6 | Best scores 66%/94% | Maximum over ~20 noisy checks on the same 50 poses | Statistical fact | Report final checkpoints with intervals; untouched test set |
| 7 | Most errors in section 6 | Manual multi-stage chain with pasted commands and copied launchers | Observed | One curriculum driver per seed with an automatic manifest; fix launchers |
| 8 | Position-only 10% | The gripper always starts above the nominal cube; the policy never had to reach | Confirmed by the configs | Widen positions and the start pose; no input trick fixes this |

### 12.2 Rotation failure is probably an input problem

**Confirmed in code.** The observation contains the cube quaternion at indices 19–22 (`OBS_LAYOUT['cube_quat']`). `VecNormalize` computes `(x − mean) / sqrt(var + 1e-8)` per input and clips to ±10 (`clip_obs: 10`). All stages so far trained with zero yaw, so the quaternion hardly varies and its standard deviation is tiny. A cube turned by 45° has `qz = sin(22.5°) ≈ 0.38`, which lands at or near the +10 clip, far outside anything the network saw. Illustration: in the local smoke run (trained without yaw) the `qz` standard deviation is 0.0006, so a 45° cube maps to 607 standard deviations before clipping. The real runs will have a larger spread from carrying, but the mechanism is the same.

The scripted expert **never reads the cube orientation** (`scripted_policy.py` uses only positions, opening, contacts and joint speed) and still stacked 20/20 with ±45° yaw. With this gripper, orientation information is not needed to succeed.

**Hypothesis.** Much of the rotation-only failure is the network reacting to saturated orientation inputs, not rotated cubes being physically hard to grasp.

**Check.**

1. Print the normalization statistics with script A (12.10). Expect a `cube_quat` standard deviation far below 0.38.
2. Re-run the rotation-only set with the orientation input replaced by the identity `(1, 0, 0, 0)` using script B. If success rises clearly toward the ±2 cm level, the hypothesis holds. Hiding the quaternion also hides tilt during carrying, but the policy was trained with near-identity values, so this effect is small.

**Fix.**

- When the yaw ladder (stage K) starts, do not reuse the old `cube_quat` statistics. Reset those entries to suit the new yaw range, or re-estimate all statistics from a short rollout at the new distribution before training.
- Longer term, and only in a fresh run because the input size changes: replace the quaternion with features that respect the cube's 90° symmetry, for example `cos 4ψ`, `sin 4ψ` and a tilt measure. At the moment +45° and −45° are the same physical cube but very different inputs.
- Do **not** add a wrist-yaw action before running the check: the expert shows it is not required, and changing the action size breaks transfer.

### 12.3 Normalization statistics stop adapting across stages

**Confirmed in code.** SB3's `RunningMeanStd` keeps a running count with no forgetting. `--init-from` loads the previous stage's `VecNormalize`, including that count. After several million samples from narrow ranges, a 1M-step stage at a wider range only partly moves the mean and variance. Positions at the edge of the new range are therefore mapped to larger normalized values than fresh statistics would give, and that mapping keeps drifting throughout the stage.

**Fix.** After loading statistics for a transfer (`train_ppo.py`, right after `VecNormalize.load`), cap the count, for example `vec.obs_rms.count = min(vec.obs_rms.count, 50_000)`, so the statistics adapt early in the stage. Alternatively, replace running statistics for position and orientation inputs with fixed scaling from known bounds (the environment already defines `_OBS_BOUND`). Record which option was used; it is part of the method.

### 12.4 Action-noise growth and KL instability

**Confirmed in code (SB3 2.4.1 as installed).**

- `train/std` is the **mean over the four action dimensions** of `exp(log_std)`. A value of 4.9 could be one dimension near 19 and three near 0.1.
- Sampled actions are clipped to [−1, 1] before they reach the environment, but the unclipped sample is stored and trained on.
- The entropy bonus (`ent_coef: 0.01`) pushes every `log σ` upward by a constant amount. SB3 does not bound `log σ` for PPO.
- `--init-from` copies `log_std` with the weights, so whatever σ reached in one stage is where the next stage starts.
- The `target_kl` check runs **before** each minibatch update. "Early stopping at step 0" means it stopped inside the first epoch. With 4 workers × 512 steps and batch 256, that is at most 7 of the 80 planned updates for that rollout.

**Hypothesis.** On a dimension where clipping makes the size of σ irrelevant (an action the policy always wants at ±1, plausibly the gripper), nothing resists the entropy push, so σ keeps growing. Dimensions that need precision (x/y/z near placement) may have small σ. There, one optimizer step moves the mean by a large fraction of σ, which produces very large KL values (0.29, 2.39) and the immediate early stops. Separately, with σ ≈ 5 on a dimension, about 84% of sampled actions on it are saturated. Training then sees bang-bang noise while deterministic evaluation uses the mean. That makes the training signal for fine placement noisy and helps explain why checkpoint quality fluctuates.

**Check.**

1. Per-dimension σ of the saved models (script A).
2. In each run, compare `rollout/success_rate` in `progress.csv` (stochastic actions) with the deterministic validation success in `eval_log.csv`. A large gap supports this explanation.
3. Count how many updates stopped early.

**Fix.** Apply one controlled change set to both seeds at ±4 cm with the same budget, then compare final checkpoints with the current finals (58%/88%):

- `ent_coef: 0.0` for fine-tuning stages. Keep 0.01 only for learning from scratch, where the entropy-zero lift experiment showed exploration is needed.
- After loading transferred weights, clamp every action σ into a sensible band (code below).
- Learning rate `1e-4`, or a linear decay, for fine-tuning.
- Larger, less noisy updates: 16 workers × `n_steps: 512` = 8,192 transitions per update, `batch_size: 1024`, `n_epochs: 5`. Keep `target_kl` around 0.03 only as a safety net.
- If PPO stays unstable: SAC squashes actions with tanh and avoids this particular problem. It is a different method and must be presented as one.

The σ clamp goes in `train_ppo.py`, in the `init_from` block right after `load_state_dict` (around lines 207–210):

```python
with torch.no_grad():
    model.policy.log_std.clamp_(math.log(0.1), math.log(1.0))
```

### 12.5 Stage-3 trap: cube on target but never "released"

**Confirmed in code.** Success requires all of the following for 10 consecutive steps: support contact, xy error ≤ 1.5 cm, z error ≤ 0.9 cm, tilt ≤ 5°, low linear and angular speed, gripper opening ≥ 0.65 **and no robot part touching the cube**. In stage 3 (cube supported and aligned) the `stable` term pays 0.5 for opening, 0.25 for being released and 0.25 for flatness. The end-effector target may lead the hand by up to 3 cm. A policy that keeps commanding downward therefore presses on the cube, and after opening the fingers or palm can still touch it. Open-but-touching earns about −0.21 per step (−0.29 if still closed), versus 0 for success. That is a weak incentive for a hard exploratory step: open **and** move up. The scripted expert takes exactly this extra step. It pulls its target back onto the arm before opening and then retreats. The deterministic gripper action must also be roughly +0.3 or more to reach the 0.65 opening threshold.

**Hypothesis.** This would explain why fixed-stack seeds 0/1 ended in stage 3 without success, why seed 1 scored 0/50 at ±1 cm, and some ±4 cm placement or release failures.

**Check.** Automatic failure labels (12.7) on the ±4 cm validation episodes and on seed 1's stack runs. If "on target, open, still touching" or "on target, not opened enough" dominates, the hypothesis holds.

**Fix, only if confirmed.** Keep the detector strict. Change the stage-3 reward, for example `stable = 0.25·open + 0.5·released + 0.25·flat`, and/or add a small capped term for raising the pinch point after release. A reward change is a new experiment: give it a new config name and report it.

### 12.6 Checkpoint selection and the seed-1 lineage

**Confirmed in code.** `HeldOutEvalCallback` (`callbacks.py`) keeps the checkpoint with the best `(success_rate, mean_return)`. If every check scores 0%, "best" is decided by mean return alone, on poses the policy was not trained for. That was the case for the easier-start lift stage, which was validated on the wide set (0/20 for all seeds). `--init-from` then uses `best_model.zip` by default, so the ±1 cm lift stage may have started from an essentially arbitrary checkpoint. This is the provenance concern in section 7.

**Fix.**

- In every curriculum stage, set `eval.path` to a pose set from that stage's own training range. Transfer `final` unless a different choice is declared in advance.
- Do not drop seed 1. Rerun the final protocol for all declared seeds (ideally five) and report each one, including failures.

### 12.7 Automatic failure labels instead of video-only diagnosis

Section 5 asks whether the remaining ±4 cm failures are grasp, carry, release, tilt or settling problems. Video answers that for a few episodes. The environment already computes the answer for every episode. Proposed change: in `rollout()` (`project-files/agents/common.py`), label each episode from its step infos. This needs gripper opening and robot contact added to `info['stack']` in `stacking_env.py`.

| Label | Rule |
|---|---|
| `no_grasp` | Highest stage 0 |
| `lost_in_lift` | Highest stage 1 |
| `carry_or_align` | Highest stage 2; also report the final xy error |
| `not_opened` | Reached stage 3; opening mostly below 0.65 there |
| `still_touching` | Reached stage 3; open but robot contact |
| `tilted` / `not_settled` | Reached stage 3; tilt above 5° or speed limits exceeded |
| `knocked_away` | Failure flag `cube_out_of_reach` |

Report the label counts next to the success rate in every evaluation JSON. This turns "watch ten videos" into a table for all 50 episodes, per seed and checkpoint, and videos then only need to illustrate the dominant label.

### 12.8 Reporting, reproducibility and operations

**Uncertainty.** With 50 poses, 95% Wilson intervals are wide:

| Result | 95% interval |
|---|---|
| 33/50 (66%) | 52–78% |
| 29/50 (58%) | 44–71% |
| 47/50 (94%) | 84–98% |
| 44/50 (88%) | 76–94% |
| 50/50 (100%) | 93–100% |
| Rotation-only 22/50 vs 27/50 | 31–58% vs 40–67% (overlapping) |
| Wide 1/20 and 4/20 | 1–24% and 8–42% |

- **Best versus final.** "Best" is the maximum over ~20 noisy checks on the same poses, so it is biased upward. Seed 0's 66% best and 58% final are within each other's intervals. Report final checkpoints, and score any selected checkpoint on a fresh, larger untouched set (for example 200 poses from a new seed, never used for selection).
- **Reproducibility.** The stage configs (for example `stack_overnight_jitter2cm`) and the 3 cm/4 cm pose sets exist only on VSC, in `results/` copies or in chat history, and the transfer commands were typed by hand. The "reproducible PPO training" claim in section 1 needs every stage config, pose set and command committed to Git.
- **Curriculum driver.** Most errors in section 6 come from chaining stages by hand. There are two options:
    - (a) A small driver that runs a declared list of stages for one seed in one job and writes a manifest: parent run, checkpoint used, budget and pose-set hash.
    - (b) Better for the final protocol: a single run in which a callback widens the spawn range whenever rolling training success passes a threshold. With one counter, "total interactions" is exact, and "direct versus curriculum at equal budget" becomes a clean comparison. Option (b) needs a small environment method to change spawn ranges at reset, because `StackConfig` is frozen.
- **Launchers.** `evaluate-small.slurm`, `evaluate-stack-small.slurm`, `inspect-policy.slurm` and `diagnose-grasp.slurm` were copied from `train.slurm` and still contain `#SBATCH --array=0-2`. Each therefore runs three identical copies that write the same outputs or fail on "refusing to overwrite". `evaluate-small.slurm` also runs `make_eval_set.py`, which exits with code 1 when the set already exists, and that stops the job under `set -e`. Remove the array line and give each launcher its own job name. Check whether job 62734182 also ran `_1`/`_2` copies.
- **Compute.** All training used 4 CPUs and 4 workers (about 46–53 minutes per 4.1M steps). Run the prepared `benchmark.slurm`. If it scales, move to 16 workers: training gets faster, and you get the larger rollouts recommended in 12.4.
- **Reward constant.** `failure_penalty: 100` equals 1/(1 − γ) only for γ = 0.99. If γ is raised, knocking the cube away becomes cheaper than playing on, so change the cap together with γ.
- **Start pose.** The position-only failures (10%) are expected because the gripper always starts directly above the nominal cube. Treat the start pose as its own ladder (stage L): randomize it gradually or move it back toward `(0.14, 0.50, 0.18)`.

### 12.9 Recommended order

1. **Before the coach meeting, without training:** run scripts A and B on the current final and best models. Add the failure labels and re-evaluate both seeds' ±4 cm finals. This answers concerns 4 and 7–9 in section 7 and the open question in section 5 with numbers.
2. **One controlled fix at ±4 cm:** apply the change set from 12.4 to both seeds with an equal budget and compare final checkpoints.
3. **Housekeeping:** commit the stage configs and pose sets, fix the launchers, build the curriculum driver and reserve an untouched test set.
4. **Full protocol rerun for all declared seeds,** including seed 1. This is the source of the report numbers.
5. **Then** the yaw ladder (with the normalization fix from 12.2/12.3) and the start-pose ladder.

Additional coach question: *Is starting the gripper directly above the cube an acceptable curriculum stage, if it is disclosed and the original start is reported separately?*

### 12.10 Check scripts

Run these from the repository root with the project environment active, passing a run directory as the first argument. Both only read files. Script B simulates the 50 rotation-only poses twice, which takes one to a few minutes on a CPU. Both were tested locally on a smoke run.

**A. Action noise per dimension and normalization statistics**

```python
import pickle, sys
from pathlib import Path
import numpy as np
from stable_baselines3 import PPO

run = Path(sys.argv[1])
model = PPO.load(str(run / 'final_model.zip'), device='cpu')
print('action std (dx, dy, dz, grip):', model.policy.log_std.exp().detach().numpy().round(3))
with open(run / 'vecnormalize.pkl', 'rb') as handle:
    stats = pickle.load(handle)
mean, std = stats.obs_rms.mean, np.sqrt(stats.obs_rms.var + stats.epsilon)
print('statistics sample count:', int(stats.obs_rms.count))
print('cube_pos std [m]:', std[16:19].round(4))
print('cube_quat std:', std[19:23].round(4))
print('45 deg yaw -> normalised qz:', round(float((0.383 - mean[22]) / std[22]), 1), '(clip at 10)')
```

**B. Rotation-only evaluation with the orientation input hidden**

```python
import sys
from pathlib import Path
sys.path.insert(0, 'project-files')
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from agents.common import (OBS_LAYOUT, evaluate_on_poses, load_config, load_eval_set,
                           make_env_fn, make_stack_config, sb3_actor)

run = Path(sys.argv[1])
cfg = make_stack_config(load_config(run / 'config.yaml')['env'])
stats = VecNormalize.load(str(run / 'vecnormalize.pkl'), DummyVecEnv([make_env_fn(cfg)]))
stats.training = stats.norm_reward = False
actor = sb3_actor(PPO.load(str(run / 'final_model.zip'), device='cpu'), stats)

def hide_orientation(obs):
    obs = obs.copy()
    obs[OBS_LAYOUT['cube_quat']] = (1.0, 0.0, 0.0, 0.0)
    return actor(obs)

poses = load_eval_set('project-files/evaluation/rotation_only_v1.json')['poses']
env = make_env_fn(cfg)()
for label, act in (('as trained', actor), ('orientation hidden', hide_orientation)):
    summary, _ = evaluate_on_poses(env, act, poses)
    print(label, 'success', summary['success_rate'], 'grasp', summary['grasp_rate'])
env.close()
stats.close()
```

For a best checkpoint, replace `final_model.zip`/`vecnormalize.pkl` with `best_model.zip`/`best_vecnormalize.pkl`. Never mix a model with another run's statistics.

## 13. Measured checkpoint audit: what the proposed explanations got right and wrong

**Evidence update: 17 November 2026, approximately 16:45–16:46 CET.** Section 12 is retained as a historical code review and hypothesis list. The measurements here supersede its stronger unverified claims; its proposed fixes are not all implemented or recommended.

### 13.1 Completed ±4 cm video diagnosis

Job **62734182** completed in **1 minute 15 seconds**, exit **0:0**. It exported the first ten saved ±4 cm validation poses using seed 0's best KL-threshold model at **900,000 steps**. Episodes 0, 1, 6, 7, 8 and 9 succeeded; episodes 2–5 failed. The subset score is **6/10**; the checkpoint's full validation score is **33/50 (66%)**.

The video was pushed to `lito` in commit **21ffe96** as `diagnostics/stack-4cm-seed0-best.mp4`, retrieved and inspected:

| Episode | Recorded maximum stage | Observed behavior |
|---|---:|---|
| 2 | 1 | Tips/pushes cube away after contact; fails to recover |
| 3 | 2 | Lifts a tilted cube and leaves it tilted near/on the target |
| 4 | 2 | Carries a tilted cube; resulting placement does not satisfy success |
| 5 | 0 | Briefly knocks cube upward without registering a valid grasp; fails to recover |

This is not simply a policy that refuses to open. Grasp quality, orientation during transport, placement accuracy and recovery all matter. Retain strict detector thresholds; accepting the visibly tilted results would change the task rather than solve it.

### 13.2 Diagnostic implementation and provenance

Added `project-files/agents/audit_policy.py`, `audit-policies.slurm` and `docs/policy-audit.md`, pushed as **de73ac7**. Local engineering verification exercised the four control/masking conditions, two trace episodes and 80 step rows on a smoke model. That local performance is not research evidence.

VSC job **62735204** completed in **1 minute 10 seconds**, exit **0:0**. It audited matching **best** policy/normalizer pairs from:

- Seed 0: source job **62733307**, selected ±4 cm success 66%.
- Seed 2: source job **62733308**, selected ±4 cm success 92%. This is not seed 2's older 94% checkpoint from job 62732030.

The tool made no training updates or source-file changes. It froze normalization and asserted that count, mean and variance did not change. It saved checkpoint, normalizer, configuration and dataset hashes, per-episode outcomes and all-step contact/tilt/alignment/release traces.

Reports were pushed as **bbecb91**:

- `results/policy-audit-20261117/seed0.json`
- `results/policy-audit-20261117/seed2.json`

The large `traces.csv` files remain under the VSC audit directories unless separately exported. Reports include event summaries and final trace states, not every intermediate CSV row.

### 13.3 Action noise is uneven across movement dimensions

| Best checkpoint | X std | Y std | Z std | Gripper std | Normalization count |
|---|---:|---:|---:|---:|---:|
| Seed 0 | 0.0818 | 2.5397 | 2.1361 | 0.2943 | 9,268,036 |
| Seed 2 | 6.3481 | 9.8766 | 0.1099 | 0.0768 | 10,042,036 |

These are standard deviations of the learned action distribution before action clipping. They are not measured hand displacements. The mean logged `train/std` concealed large differences across dimensions. In particular, the hypothesis that gripper noise explained seed 2's large average is contradicted: its large noise is in **X and Y**, while gripper noise is small.

Large noise affects stochastic rollout collection, but deterministic evaluation uses the policy mean. The noise statistics alone do not prove why deterministic stacking fails. The entropy comparison in section 14 tests one proposed intervention and did not support it.

### 13.4 Actual quaternion inputs did not hit the initial clip

The actual checkpoints differ sharply from the smoke-model example in section 12:

| Quantity | Seed 0 | Seed 2 |
|---|---:|---:|
| Cube quaternion qz standard deviation | 0.06775 | 0.08066 |
| Largest absolute normalized initial quaternion component on rotated set | 5.249 | 4.427 |
| Fraction of initial quaternion components beyond ±10 clip | 0% | 0% |

**Correction:** the actual rotation-only initial quaternion inputs were **not clipped**. The smoke model's approximately 607-standard-deviation example did not represent these trained policies. During training, grasping, carrying and failed manipulation generated orientation variation even though reset yaw was fixed.

Inputs several standard deviations away can still affect behavior, and these measurements cover episode initialization rather than every trajectory step. Nevertheless, the specific initial-clipping explanation is not supported here. Do not reset normalization on the strength of the smoke result. The inherited count confirms a long history, not that this history is harmful; no controlled statistics-reset/count-capping experiment has been performed.

### 13.5 Paired orientation masking, with unrotated control

The physical rotated set has 50 poses at nominal XY with varied yaw. Its paired physical unrotated control uses exactly the same XYZ/order but identity reset quaternion. For each, evaluate the same checkpoint and frozen normalizer with either normal observation or identity quaternion substituted into the policy input **at every step**. Physics is never changed by observation masking.

| Seed | Rotated, normal input | Rotated, masked input | Unrotated, normal | Unrotated, masked |
|---|---:|---:|---:|---:|
| 0 | 32/50 (64%) | 34/50 (68%) | 50/50 | 50/50 |
| 2 | 28/50 (56%) | 40/50 (80%) | 50/50 | 50/50 |

All four conditions for both seeds reported **100% grasp rate**.

| Paired changes under masking | Seed 0 | Seed 2 |
|---|---:|---:|
| Normal failed, masked succeeded | 7 | 14 |
| Normal succeeded, masked failed | 5 | 2 |
| Net additional successes | 2 | 12 |

Seed 2 shows a substantial descriptive improvement under this input ablation; seed 0 has mixed episode-level changes and a small net gain. This supports **orientation-input sensitivity for seed 2**, not a universal normalization-clipping explanation or a deployable masking fix. Masking also hides tilt during transport, and the control's 50/50 result can conceal more subtle behavioral changes. These are adaptive diagnostics, not untouched final-test results.

### 13.6 Failure events across all 50 ±4 cm poses

The original best scores were reproduced: **33 successes for seed 0, 46 for seed 2**.

| Observed event among failed episodes only | Seed 0: 17 failures | Seed 2: 4 failures |
|---|---:|---:|
| Ever registered grasp | 15 | 4 |
| Ever lifted while grasped | 9 | 3 |
| Ever supported and XY-aligned | 3 | 2 |
| Ever open but still touching while supported/aligned | 2 | 0 |
| Ever tilted while supported/aligned | 2 | 2 |
| Lost grasp after lift while not contacting target | 4 | 3 |

Flags overlap; they are observations, not mutually exclusive causal failure labels. A brief open-touching event can occur during normal release, and losing grasp may be intentional. Conversely, `ever_tilted_on_target` requires XY alignment, so it misses visibly tilted placements outside the alignment threshold.

The seed-0 failures include missed acquisition, failed lift, offset supported placements and tilted placements. For example, episodes 3 and 4 finish released and supported but tilted by about **25.8° and 39.8°**, with XY errors **2.23 cm and 2.74 cm** (tolerance 1.5 cm). Seed 2's failures likewise include tilt, loss during transport/placement and acquisition failure.

**Decision:** a release-only reward change is not justified as the dominant fix. Do not relax alignment, tilt or release success thresholds.

### 13.7 Corrections to the earlier code-review recommendations

- Statistics never forget, but they **continue adapting**. Whether adaptation is too slow is an untested causal hypothesis. Capping/re-estimating changes the input mapping seen by inherited weights and may harm competence.
- The scripted expert succeeding without reading quaternion proves orientation input is unnecessary for that controller on those tested episodes, not that rotated grasps are mechanically identical or that PPO must have an input-only problem.
- Earlier entropy-zero lift failures do not prove entropy 0.01 is necessary or optimal.
- Diagnostic launchers inherit array directives, but explicit submissions with `--array=0` override them. The observed submitted diagnostic jobs did not automatically run three copies merely because the copied file contained `--array=0-2`.
- A zero-success best checkpoint may still encode reaching/grasping; calling it essentially random is unsupported. Seed-1 lineage needs provenance inspection.
- Wilson intervals are useful descriptive uncertainty, but overlap is not a formal equivalence/no-regression test. Reused validation poses also warrant paired outcomes and checkpoint-selection caveats.
- Changing entropy, learning rate, noise clamps, normalization and worker counts together would prevent attributing an effect to one change. We instead implemented the entropy-only comparison below.

## 14. Controlled entropy fine-tuning comparison: negative result

### 14.1 Question and protocol

**Question:** does removing the entropy bonus improve precision and final stacking success when fine-tuning these selected ±4 cm policies?

Prepared and locally configuration-checked `compare-entropy.slurm` and `docs/entropy-comparison.md`, pushed as **d70395b**. Submitted once as array job **62735412**. Each seed's two branches inherited its exact same source **best** checkpoint, matching normalizer and configuration; each started a fresh optimizer. Source artifact and validation-set hashes were printed in the job logs.

| Index | Seed | Source best checkpoint | Entropy coefficient |
|---|---:|---|---:|
| 0 | 0 | 62733307, 66% selected validation | 0.01 control |
| 1 | 0 | Same as index 0 | 0.00 trial |
| 2 | 2 | 62733308, 92% selected validation | 0.01 control |
| 3 | 2 | Same as index 2 | 0.00 trial |

Both branches used **1,024,000 additional aggregate transitions**, four workers, learning rate 0.0003, target KL 0.02, identical reward, easy ready pose, XY ±4 cm, zero yaw and the same 50-pose validation set. Inherited action noise was **not** clamped or reset. Normalization was **not** reset. Within each pair, only entropy coefficient differed among learning settings; experiment names differed for bookkeeping. Identical seeds do not keep trajectories identical after policies diverge.

This is a controlled diagnostic conditional on selected seeds 0 and 2 and their current histories, not a fresh unbiased three-seed comparison of complete methods. Seed 1 remains an unsuccessful earlier run and must not disappear from the report.

### 14.2 Completed jobs and final outcomes

All four completed with exit **0:0**. Results were supplied approximately **17:08 CET**.

| Index | Seed / branch | Job elapsed | Final stack success | Grasp rate | Mean steps to success | Final mean action std | Final approximate KL |
|---|---|---|---:|---:|---:|---:|---:|
| 0 | 0 / control | 12:13 | **36/50 (72%)** | 92% | 44.2 | 1.38 | 0.03706 |
| 1 | 0 / entropy zero | 16:10 | **24/50 (48%)** | 96% | 70.0 | 1.20 | 0.01335 |
| 2 | 2 / control | 12:46 | **46/50 (92%)** | 100% | 45.8 | 3.98 | 0.01647 |
| 3 | 2 / entropy zero | 10:55 | **40/50 (80%)** | 98% | 35.1 | 3.86 | 0.01589 |

All nominal evaluations succeeded; no final evaluation failure flags were reported. Failure flags are separate from unsuccessful time-limited stacking episodes. Mean return was approximately −78, −113, −41.3 and −53.8 for indices 0–3 respectively. Final mean maximum stages were 3.28, 2.90, 3.84 and 3.58.

For seed 0, entropy zero was **24 percentage points worse** than control (12 fewer successful poses). For seed 2, it was **12 percentage points worse** (six fewer). These are final-checkpoint validation results; we have not yet collected the branch-level paired pose identities or an independent test. Do not label the effect statistically established across general training randomness from two selected pairs alone.

The shorter mean successful-episode length of seed-2 entropy zero does not make it the better policy: fewer episodes succeeded, so this duration is conditional on a changed successful subset.

### 14.3 Interpretation and decision

**Observed:** disabling the entropy bonus reduced average action standard deviation slightly but lowered final stacking success in both matched pairs. The control coefficients performed better under this budget and setup.

**Decision:** retain **entropy coefficient 0.01** for this configuration. Do **not** adopt entropy zero as the proposed precision fix, and do not combine it with multiple untested changes to rescue the hypothesis. Preserve both trial and control artifacts as a useful negative result.

The finding does not establish that 0.01 is universally optimal, that all action-noise interventions are harmful, or that large directional standard deviations are benign. It specifically fails to support **removing the entropy bonus alone** in this inherited-policy fine-tuning setup. Deterministic mean-policy behavior, clipped stochastic training actions, inherited variance and optimization interact; a large std by itself is not a complete diagnosis.

Large KL/early-stop messages remain expected possible optimizer behavior. The target check is not a hard upper bound on reported KL. `n_updates` counts SB3 epoch iterations, not a direct count of minibatch optimizer steps; early stopping affects the relationship.

### 14.4 Current blockers and next priorities after this result

1. **Performance remains seed-dependent:** the stronger current control is 92%, the weaker 72% at ±4 cm; earlier seed 1 remains unsuccessful.
2. **Broad generalization is still incomplete:** none of this experiment establishes ±5 cm X / ±10 cm Y / yaw robustness.
3. **Orientation sensitivity is real for seed 2, but initial clipping is not its demonstrated cause.** Do not reset statistics based on the smoke example.
4. **Grasp quality, tilt, placement offset and recovery remain relevant.** The numeric and video evidence does not identify release-only reward shaping as the principal intervention.
5. **The next useful work is consolidation and analysis:** export all four resolved configs, summaries, validation histories and selected final per-pose evaluations; draw learning curves; prepare the coach explanation and resource/throughput study.
6. Preserve stronger checkpoints. Seed 0's new control final 72% exceeds its earlier selected 66% on the reused validation set; seed 2's older selected 94% remains distinct from the new control final 92%. These are different selection regimes and histories, not an independent ranking.
7. Before claiming a fix, predeclare another single targeted intervention from evidence, compare matched sources/budgets and evaluate independently. Do not immediately expand range merely to continue submitting jobs.

### 14.5 Files, synchronization and current status

Tools and launchers are on `lito`; audit JSONs were committed as `bbecb91`. The entropy-comparison final results above currently come from user-supplied SLURM output in the conversation. No subsequent push of all four branch result files has been confirmed. Their models, normalizers and detailed histories remain on VSC under the `RUN_DIR=` paths in:

```text
entropy-compare-62735412_0.out
entropy-compare-62735412_1.out
entropy-compare-62735412_2.out
entropy-compare-62735412_3.out
```

**Current state:** audit complete; entropy-only comparison complete; no new training submitted after it in this conversation. The journal is now being updated to preserve these findings. Earlier sections retain chronological recommendations; where they conflict, sections 13–14 and the current summary take precedence.

## 15. Precision audit, movement-increment comparison and current diagnosis

**Evidence update: 17 November 2026, evening.** This section records the precision audit and the second negative fine-tuning comparison. It then states the current best diagnosis and proposal. Where it conflicts with sections 12–14, this section takes precedence. Items are labelled **measured** (VSC policy results), **local simulation** (scripted controllers on the local machine, not learned policies) or **hypothesis**.

### 15.1 Precision audit (measured)

The extended `audit_policy.py` (commit **6172866**, job **62736305**, exit 0:0, 37 s) traced the same best checkpoints on the 50 saved ±4 cm poses. It reproduced the earlier scores (33/50 and 46/50). Median absolute world-Y offset between gripper pinch point and cube just before the first measured gripper-closing event:

| Seed | Successful episodes | Failed episodes |
|---|---:|---:|
| 0 | 3.21 mm (33) | 12.61 mm (17) |
| 2 | 1.86 mm (46) | 10.18 mm (4) |

World Y is the finger-closing direction in the top-down pose. Y actions were saturated (|action| ≥ 0.999) in roughly 95–100% of steps in many approach, carry and placement stages. These are step-weighted fractions, so long stalled failures contribute more rows. The offsets are descriptive: harder start poses may cause both a larger offset and the failure.

Earlier pose-level breakdown of the same audit (section 13 data):

- Seed 0 succeeds in 95% of episodes with |Y offset| < 1.9 cm, 73% between 1.9 and 3 cm, and 20% above 3 cm. X offset matters much less.
- On the rotation-only set, both seeds succeed in 93–100% of episodes below 15° yaw, but only 12% (seed 0) and 6% (seed 2) between 30° and 45°.

### 15.2 Physical feasibility and clearance (local simulation)

These checks used scripted controllers, not learned policies:

- The scripted expert succeeded on **all 50** rotation-only poses, including **17/17 between 30° and 45°**, using the same gripper, four-value action interface and easy ready pose. Rotated cubes are graspable with this interface. The learned failures are behavioural, not a hardware limit.
- Open finger gap ≈ 6.9 cm. Clearance per side between finger pad and cube: 1.46 cm at 0° yaw, 1.01 cm at 15°, 0.73 cm at 30°, 0.63 cm at 45°. Centring requirements tighten as yaw grows, matching the yaw-dependent success drop.
- Steady-state centring error over the cube at 1 cm maximum increment: about 1.4 cm mean (3.0 cm max) for ±1 control on the measured pinch, 0.4 cm (0.75 cm max) for ±1 control on the commanded target, and 0.13 cm for graded control like the expert's.

### 15.3 Movement-increment comparison: negative result (measured)

Protocol (commit **1f4be4b**, `compare-precision.slurm`, `docs/precision-comparison.md`): per seed, two transfers from the same best checkpoint and normalizer. They used fresh optimizers, 1,024,000 new transitions each and otherwise identical settings. Only `env.ee_delta_limit` differed: 0.01 m (control) versus 0.005 m (trial).

| Seed | Control, 1 cm | Trial, 0.5 cm |
|---|---:|---:|
| 0 | 36/50 (72%) | 30/50 (60%) |
| 2 | 46/50 (92%) | 31/50 (62%) |

The controls reproduced the entropy-comparison controls exactly (36/50 and 46/50), which supports run reproducibility. Successful trial episodes took roughly twice as many steps. Seed 0's grasp rate improved under the trial but full stacking declined. Seed 2's grasp rate also declined.

**Decision:** keep the 1 cm increment. This does not show that precision is irrelevant. Halving the increment changes the transition dynamics that the inherited policy was trained on, so the trial measures disruption plus 1M steps of re-adaptation, not the value of finer control. The source checkpoints were not evaluated at 0.5 cm without training, so the immediate disruption was not separated from learning.

### 15.4 Current diagnosis

**Most likely problem (supported by several measurements, causal link not yet proven):** the policies place the gripper imprecisely relative to the cube before closing, especially along the closing (Y) direction. They do this with mostly saturated, full-speed actions. Off-centre closing pushes or tips the cube. The visible consequences are the failure types already recorded: failed acquisition, tilted cubes in the hand, tilted or offset placements (2–3 cm), and loss during transport. This explains in one mechanism:

- the Y-offset dependence of seed 0;
- the yaw dependence, because clearance shrinks from 1.46 to 0.63 cm;
- why the expert, which centres to within 4 mm and moves with graded actions, succeeds where the policies fail.

**Why the reward does not fix this (confirmed in code).**

1. **Centring pays almost nothing.** The stage-0 reach term is `1 − tanh(5·distance)`. Moving from a 12.6 mm offset (median failure) to 3.2 mm (median success) raises it from 0.937 to 0.984, worth about **0.008 per step**. Registering any grasp, centred or not, raises the per-step reward by at least **0.167**, about 21 times more. The reward therefore says "close as soon as a grasp registers", not "centre first". The 100% grasp rates alongside many failures fit this.
2. **Tilt is ignored until the very end.** Lift and align credit (stages 1–2) are independent of cube tilt. Tilt enters only in stage 3, as 0.25 of the stable term, once the cube already rests on the target. Carrying a 30°-tilted cube earns the same as carrying a flat one.

**Why the two fine-tuning knobs failed (hypothesis).** Entropy removal and the smaller increment both changed how the inherited policies explore or move, without changing what they are rewarded for. Both disrupted competent, saturated policies, and neither gave a stronger signal for precise centring or flat grasps.

### 15.5 Proposal

**Now (agreed): pause parameter changes.**

1. Preserve both negative comparisons (entropy and increment) with all eight branch configs, summaries, validation histories and per-pose final outcomes. Push the lightweight files; keep models on VSC.
2. Consolidate learning curves (all seeds and stages, including seed 1 and failed branches) and the failure evidence in sections 13–15.
3. Prepare the coach discussion around this story:
   - A learned stack works at ±4 cm (final 72% and 92% on the two continued seeds).
   - Failures are precision failures (off-centre closing, then tilt or offset).
   - Two single-factor fine-tuning interventions were tested and did not help.
   - The expert proves the task is feasible, including 30–45° yaw.
   - The reward currently pays almost nothing for the precision that matters.

**After the coach meeting: one experiment, chosen together with the coach.**

- **Option A (pure RL, recommended first): make precision pay in the reward.** Change one thing: scale stage 1–2 credit by cube flatness. For example, multiply the lift and align terms by `clip(1 − tilt/15°, 0, 1)`, so a tilted carried cube earns less than a flat one. Stage ordering stays intact. Unlike the two failed trials, this leaves the environment dynamics and action meaning unchanged, so the inherited policy initially behaves exactly as before and only the learning signal changes. A sharper centring term before closing (for example a second reach term on the closing-axis offset with a millimetre-scale slope) is the alternative. Run one of the two, not both.
  - **Setup:** the same matched design as before, but with at least two training seeds per branch, because the two pairs so far cannot separate effect from run-to-run noise.
  - **Primary outcome:** final success on a **new** ±4 cm set of 200 poses that was never used for selection, paired by pose.
  - **Secondary outcomes:** closing-axis offset at closing, tilt-in-hand events, and the rotation-only 30–45° bin.
  - **Disclosure:** report it as a reward-design change.
- **Option B (different method): demonstration-initialised PPO.** Behaviour-clone the scripted expert, which is 100% on rotation-only and wide poses and uses graded actions, then fine-tune with PPO. This is the most likely route to broad generalisation in the remaining time. It is a distinct method and must be disclosed and compared against pure PPO, not presented as the same approach.

**Coach questions to add:**

- Is a reward change targeting grasp quality an acceptable next step, or should the remaining time go to demonstration-initialised PPO?
- Is the current ±4 cm learned result, with this failure analysis, a sufficient core result for the poster and report?

**Do not:** expand the spawn range, start yaw training, or combine several changes before one of these options has been tested and evaluated on an untouched set.

## 16. Authoritative update: flatness comparison, HPC evidence and next decisions

**Status through approximately 19:28 CET, 17 November 2026.** This section records the completed experiments after section 15 and the two latest outstanding jobs. It supersedes earlier proposed explanations or prospective plans where those conflict with the measured evidence. Sections 12–15 remain intact as a chronological research record. The **coach meeting was cancelled**, as reported by the user; there is no requirement to wait for it before making a method decision. The poster/report obligations described in the team plan remain separate.

### 16.1 What changed after the precision hypothesis

The measured closing offsets and saturated actions justify investigating precision, but they do not establish that the reward is the unique cause of every failure. The section-15 centring-reward arithmetic is an illustrative calculation that treats Y offset as the complete pinch-to-cube distance. It is not a measured reward difference between whole failed and successful trajectories. Likewise, negative entropy and movement-step experiments do not prove that unchanged reward caused those experiments to fail.

One smooth flatness-shaping experiment was implemented and tested. The physics, action meanings, stage bases and success detector remained unchanged. For stacking only, the existing lift and align shaping terms were multiplied by:

```text
factor = 1 - weight × (1 - exp(-(tilt_degrees / 20)²))
control: weight = 0
trial:   weight = 0.5
```

The trial factor ranges from 0.5 to 1, is smooth and has no hard cutoff. It discounts only within-stage shaping credit. It does not directly reward centring. Original configurations default to zero weight, preserving the original reward. Tests checked stage ordering, bounded discount, unchanged scripted observations/stages/success and pipeline compatibility. No detector criteria were relaxed.

### 16.2 Eight-branch flatness experiment

Training array **62737746** compared two source policies (best checkpoints from jobs 62733307 and 62733308) with continuation seeds **100 and 101**. Each continuation seed produced an original-reward control and a flatness-shaped trial. Each branch received **1,024,000 new transitions** and a fresh optimizer; matching source weights and normalization were used within each pair. Entropy 0.01, learning rate 0.0003, target KL 0.02, four workers, 1 cm maximum increment, easy ready pose, ±4 cm XY, zero yaw and the 300-step horizon were unchanged. At most four jobs ran simultaneously.

| Source policy seed | Continuation seed | Original reward: final 50-pose validation | Flatness shaping: final 50-pose validation |
|---|---:|---:|---:|
| 0 | 100 | 60% | 60% |
| 0 | 101 | 66% | 60% |
| 2 | 100 | 84% | 80% |
| 2 | 101 | 82% | 90% |

The reused validation set gave one improved pair, two worse pairs and one tie. No winner was selected from validation. Final checkpoints were then evaluated under the predeclared independent comparison below.

### 16.3 Reserved 200-pose comparison: mixed result

Evaluation job **62738112** completed with exit **0:0** in **4 minutes 13 seconds**. The predeclared set `flatness_final_200_v1.json` contains 200 new ±4 cm XY, zero-yaw poses (generator seed 20261124). It was excluded from training callbacks and checkpoint selection. All eight **final** branch checkpoints and both source checkpoints were evaluated on the same poses. The results were pushed as **ee03af9** to `results/flatness-final-62737746/`, alongside the pose file.

| Source | Continuation | Control | Flatness | Trial minus control | Poses rescued / lost by trial |
|---|---:|---:|---:|---:|---:|
| 0 | 100 | 116/200 (58%) | 114/200 (57%) | −1 percentage point | 18 / 20 |
| 0 | 101 | 122/200 (61%) | 122/200 (61%) | 0 | 24 / 24 |
| 2 | 100 | 174/200 (87%) | 169/200 (84.5%) | −2.5 percentage points | 19 / 24 |
| 2 | 101 | 171/200 (85.5%) | 187/200 (93.5%) | +8 percentage points | 22 / 6 |

Source checkpoints, before these continuations, scored **123/200 (61.5%)** for source 0 and **178/200 (89%)** for source 2. The 93.5% trial is a successful individual result, not evidence of a dependable reward improvement across the four matched pairs. Pairs are nested within two selected ancestral policies; 200 poses do not create 200 independent training runs. Do not average away seed/source dependence or promote one branch by selecting it on this set and then call its score an untouched final estimate.

**Decision:** retain the original reward as the working default. Preserve all branches, including the 93.5% flatness policy, and report the flatness result as mixed. The observed effect does not rule out every possible reward design, but it does not support routinely adopting this one. This 200-pose set has now been examined and must not serve as an untouched test for subsequent adaptive tuning.

### 16.4 Archived comparisons and reproducibility

Archive job **62737708** completed, with an empty reported error log and `ARCHIVE_DIR=.../results/controlled-comparisons-20261117T172139354359Z`. It preserved all eight earlier entropy/movement-increment branches: resolved configurations, metadata, summaries, validation histories, training metrics, final per-pose evaluations, SLURM output and learning-curve PNG/SVG files. Sources and model/normalizer hashes are recorded in the manifest. Models remain under their VSC run directories.

That archive was pushed as **1e285f5**. Its repeated controls reproduced the earlier final results exactly, which supports reproducibility under these tested conditions. Repeated controls are not extra independent seeds. Flatness final outcomes are committed, but a complete analogous archive of all flatness training histories/configurations has not yet been confirmed by the conversation; their VSC run files remain the source for those details.

The experiments now support three distinct findings:

1. Entropy zero worsened both tested matched pairs under the stated inherited-policy protocol.
2. A 0.5 cm maximum increment worsened both tested matched pairs under the stated transfer budget and horizon.
3. Smooth carry-flatness shaping produced mixed results across four continuations, with no consistent overall benefit.

These are specific experimental outcomes. They do not prove universal optimality of the original reward, entropy or action scale, nor do they establish a single root cause for generalization failures.

### 16.5 Measured simulation-throughput scaling

Job **62738229** completed in **42 seconds**, exit **0:0**, on CPU node `l33c32n3`. Three repeats used pregenerated random actions, 1,000 steps per worker and a 100-vector-step warm-up. Rendering was disabled. The timed section excluded startup and neural-network policy computation. One worker used DummyVecEnv; multiple workers used SubprocVecEnv, so the one-versus-many comparison includes a backend change.

| Workers | Mean aggregate transitions/second | Speedup versus one worker |
|---:|---:|---:|
| 1 | 1,545.8 | 1.00× |
| 4 | 4,839.9 | 3.13× |
| 16 | 10,124.6 | 6.55× |

Sixteen workers were approximately **2.09× faster than four** in this simulation test, using four times as many worker processes. This shows useful parallel scaling with diminishing returns. It does not establish full PPO speed or measured per-job credit efficiency; all cases ran within the same 16-core allocation.

Artifact: `results/hpc/wice-62738229.json`, committed and pushed as **887511a**. The earlier “nothing added to commit” message occurred because this file was already committed with identical contents; `git ls-files`, path-specific log and status confirmed it.

### 16.6 Measured complete PPO runtime scaling

Job **62738393** ran three repeats each with 4 and 16 workers on CPU node `l33c27n4`. Each timing run started from the same source seed-2 best checkpoint with a fresh optimizer and matching normalizer, used **65,536 aggregate transitions**, a **2,048-transition rollout**, batch size 256, ten epochs and one Torch thread. Ordering reversed on alternating repeats. Four workers used 512 steps per environment; sixteen used 128. Target-KL early stopping was disabled **for this fixed-workload timing test only**, not as a recommended research setting.

| Workers | Mean training transitions/second | Mean learning time | Mean collection time | Mean optimization time | Mean setup time |
|---:|---:|---:|---:|---:|---:|
| 4 | 1,903.8 | 34.42 s | 27.39 s | 7.03 s | 3.91 s |
| 16 | 3,897.0 | 16.82 s | 9.75 s | 7.06 s | 4.46 s |

Sixteen workers roughly **doubled learning throughput (2.05×)**. Collection became faster while optimizer time stayed around seven seconds. Collection includes policy inference, interprocess communication, normalization and GAE, not just MuJoCo physics. Evaluation, checkpoint IO and video are outside timed learning. Policies trained for timing are discarded; source research models are untouched.

**Caveats:** holding aggregate rollout size constant changes each worker's trajectory length and GAE bootstrapping boundaries. Runtime does not establish equal sample efficiency or final policy quality. The smaller-worker case still reserved all 16 cores in this allocation, so this experiment does not directly measure billing for a separately requested four-core job. Account credit usage remains unmeasured.

Artifact: `results/hpc/ppo-runtime-62738393.json`, committed and pushed as **eeb6481**. The GPU extension later added device labels and synchronized CUDA timing to the benchmark code; that subsequent code change does not retroactively alter this recorded CPU artifact.

### 16.7 Outstanding GPU benchmark and CPU continuations

| Job | Purpose | Latest evidence, not assumed live status |
|---|---|---|
| 62738470 | Same-node CPU versus A100 timing on debug partition | Pending for `ReqNodeNotAvail, Reserved for maintenance`; cancelled |
| **62738661** | Replacement same-node CPU versus A100 timing on regular `gpu_a100` | Submitted, then last shown **pending for `Priority`**; no GPU measurements supplied yet |
| **62738758** | Two longer original-reward ±4 cm CPU continuations | Submitted at approximately **19:28 CET**; execution/completion and policy results not supplied yet |

The GPU benchmark requests one A100 and 16 CPU cores with a 20-minute maximum, compares CPU and CUDA on the **same node**, uses explicit CUDA synchronization and rejects silent fallback when CUDA is unavailable. Physics stays on CPU; GPU policy execution is not GPU MuJoCo simulation. Any inference/transfer overhead is part of the timing outcome. Neither faster execution nor access to a stronger GPU is assumed to improve learning. Account permissions, GPU queueing and resource credits are separate matters.

CPU continuation array `62738758` resumes the **final original-reward entropy controls** from `62735412_0` (seed 0, 72% validation) and `62735412_2` (seed 2, 92% validation). Each restores optimizer state, normalization and original seed, and adds **2,048,000 aggregate transitions** in a new run directory. Its model counter should reach 3,072,000; previous curriculum interactions remain additional. Physics state/partly collected rollouts are not restored, so this is not bitwise uninterrupted training.

The continuation deliberately retains:

- Original reward, flatness weight zero; entropy **0.01**.
- **1 cm** maximum XYZ target increment and target KL **0.02**.
- **Four workers**, 512 steps per worker, one Torch thread, CPU.
- Easy ready pose `(0.20, 0.50, 0.08)` m; XY **±4 cm**, zero spawn yaw.
- 300-step episode horizon and the existing 50-pose validation set.

No larger range, changed worker count, reward modification, normalization reset or noise clamp is bundled. Each job has a two-hour maximum. It is further training of selected policies, not a new controlled hyperparameter comparison or a complete independent three-seed rerun. GPU and CPU jobs are separately scheduled; either may queue under cluster/account limits.

### 16.8 Revised plan and explicit decision points

1. **Finish the two outstanding tasks.** Read the continuation's final outcomes and full learning curves, comparing them against their actual sources on the identical validation poses. Read same-node CPU/CUDA timing when available. Keep learning-quality and hardware-runtime decisions separate.
2. **Make a method decision after this longer-training attempt.** If validation improves sustainably rather than fluctuating around a plateau, freeze the current protocol and advance one difficulty at a time: broaden positions (particularly Y), then yaw, and separately return toward the original higher/more distant ready pose. Define each next stage's distribution, budget and acceptance criterion before running it.
3. **If the weaker policy remains stuck, stop automatically extending the same setup.** Consider expert imitation followed by PPO as a separately declared method, evaluate imitation alone first, and compare it honestly with pure PPO. The expert demonstrates feasibility; it does not guarantee imitation generalizes. No demonstration-based training has been performed in the recorded experiments.
4. **Build one reproducible curriculum manifest/driver.** Record distributions, budgets, continuation seeds, source/checkpoint rules, model/normalizer hashes and total ancestor interactions. Rerun the locked chosen protocol for all **three original seeds**, including seed 1. Continuation seeds nested within two selected ancestors do not establish three-seed reliability.
5. **Use measured hardware deliberately.** Sixteen workers are a demonstrated runtime option, but test learning quality before adopting their changed rollout structure in research comparisons. Adopt CUDA only if same-node measurements show a worthwhile gain and resource cost is understood. Parallel independent jobs remain another route to faster experimental turnaround.
6. **Complete the reportable evidence while jobs run.** Preserve negative branches, selected successes and failed seed 1; consolidate learning curves, uncertainty, per-pose failures, videos, complete interaction accounting, resource measurements and scope limitations. Sparse-versus-shaped and direct-versus-curriculum comparisons remain unfinished; entropy/precision/flatness ablations do not replace them.
7. **Reserve final testing for a locked method.** The 200-pose flatness set has been examined. Use a new independently generated test set only after final protocol and selection rules are fixed; subsequent tuning invalidates its untouched status for that later design.

**Immediate target:** repeatable ±4 cm stacking across declared runs and sources. **Broader development target:** ±5 cm X, ±10 cm Y, approximately ±45° yaw, with the original ready pose assessed separately. Those numeric ranges are the team's evaluation target, not an independently verified professor-mandated success threshold. A functioning learned two-cube stack with rigorous negative-result analysis is already a genuine milestone; it is not a reason to claim general robustness or to tune indefinitely at the expense of final deliverables.

## 17. Completed continuation and decision to test expert imitation

**Evidence update: 17 November 2026, after the user supplied completed job 62738758 results.** The recorded summaries and histories were inspected from `results/continuation-62738758/branch0/` and `branch1/` on the fetched `lito` revision. This section resolves the continuation decision left open in section 16.8. Historical results and negative experiments remain part of the project; a new method must not replace them retrospectively.

### 17.1 Longer original-reward training completed, without sustained final improvement

Both continuation branches completed successfully with exit **0:0**. They resumed the original entropy-comparison control finals: source seed 0 at 72% and source seed 2 at 92% on the fixed 50-pose ±4 cm validation set. Each restored optimizer, seed and normalization and kept the original reward, entropy 0.01, 1 cm action increment, target KL 0.02, four workers, zero spawn yaw, easy ready pose and existing horizon/validation set.

| Array branch / original seed | Initial model counter | Added transitions | Final counter | Recorded run wall time | Source final success | Continuation final success |
|---|---:|---:|---:|---:|---:|---:|
| 0 / seed 0 | 1,024,000 | 2,048,000 | 3,072,000 | 1,474.81 s (24 min 34.81 s) | 36/50 (72%) | **35/50 (70%)** |
| 1 / seed 2 | 1,024,000 | 2,048,000 | 3,072,000 | 1,239.69 s (20 min 39.69 s) | 46/50 (92%) | **42/50 (84%)** |

The model counters do not include all ancestral curriculum interactions. Run wall times are the trainer's recorded timing, not a separately verified accounting of total charged allocation time. Recorded evaluation time was about **286.41 s** for branch 0 and **154.99 s** for branch 1.

The final differences are one fewer successful pose for seed 0 and four fewer for seed 2. These finite-set differences are not, by themselves, proof of statistically established regression across training randomness. They do show that the added budget did not produce a higher final score in these two continuations.

### 17.2 Entire validation history matters more than its single maximum

Each continuation recorded **41 evaluations** during the added budget. Reading all rows rather than just the last terminal table gives:

| Original seed | Observed validation range | Best recorded score and model counter | Final | Mean of last ten evaluations |
|---|---|---|---:|---:|
| 0 | 48–78% | **78% at 2,824,000** | 70% | **69.6%** |
| 2 | 76–96% | **96% at 2,074,000** | 84% | **87.2%** |

The maxima are useful checkpoints to preserve, not evidence of stable convergence or untouched test performance. These same validation poses were used repeatedly for monitoring and selection. In particular, the 96% checkpoint does not establish that extending training reliably solved the weaker-source or broad-generalization problem.

**Interpretation:** continued PPO can reach good individual checkpoints but fluctuates substantially. The new histories do not support further automatic budget extensions as the immediate strategy. Preserve the final and best pairs, their matching normalizers, all histories and source lineage. Do not rewrite the original 72%/92% controls as if the continuation always improved them.

### 17.3 Decision: pause further pure-PPO extensions and prepare a separate imitation baseline

The prior plan explicitly called for a method decision if the longer attempt failed to establish sustained improvement. That condition is now met for planning purposes. We will **not** automatically submit another pure-PPO continuation, enlarge the range, relax success thresholds or bundle optimizer/reward changes.

The next method to prepare is **behavior cloning from the scripted expert**, with closed-loop evaluation before any PPO fine-tuning. This is a distinct learning method. It must be named, budgeted, evaluated and reported separately from the pure-PPO curriculum. Expert demonstrations can provide centering, graded movement, carry and release examples, but expert feasibility does not guarantee that a student will generalize or recover from its own errors.

The proposed initial protocol is deliberately narrow:

1. **Collect a new expert demonstration dataset independently of evaluation episodes.** Use ±4 cm cube XY, zero reset yaw and the existing easy gripper start. Record episode IDs, reset poses/seeds, observed success and action/observation pairs. Keep failed teacher episodes identifiable; do not silently relabel them as successes.
2. **Use the same deployable student inputs and outputs:** 51 state observations and four end-effector/gripper actions. The student must receive no scripted phase label, waypoint, future state or expert internal memory as an extra input. Teacher internal state may generate target actions, but it must not leak into the student interface.
3. **Split demonstrations by complete episode**, not shuffled adjacent transitions. Otherwise nearly identical states from one trajectory can appear in training and validation and overstate imitation quality. Declare the split before fitting.
4. **Train fresh student seeds 0, 1 and 2 under one protocol.** They are not the two selected PPO source policies with new names. Record initialization, dataset hashes, supervised budget, loss, checkpoint rule and dependencies. Fit observation normalization only on the training split; freeze it for validation and policy rollout. Do not reset or update normalization using evaluation poses.
5. **Evaluate the cloned policy closed-loop before PPO.** Low action-prediction loss alone is insufficient. Measure successful stable released stacks, grasp rate, tilt/offset/release failures, duration and recovery. The student must act on its own evolving simulator observations rather than replay a teacher trajectory.
6. **Only then decide whether to fine-tune with PPO.** If added, give that phase its own declared interaction budget and evaluate imitation-only versus imitation-plus-PPO. Count expert data collection and PPO interactions explicitly; do not present demonstration assistance as the same sample-cost regime as pure PPO.

At this journal update, this is a **method preparation/experiment plan**. No completed VSC behavior-cloning collection, student training, closed-loop performance or PPO-after-imitation result has been supplied. Repository implementation and local smoke tests, if prepared subsequently, must be reported separately from VSC research results. No VSC imitation submission is claimed here.

### 17.4 Evaluation discipline and scope

- Keep the existing pure-PPO results, including seed 1's failed stacking, all negative comparisons and the mixed flatness experiment. They remain the baseline research evidence.
- Use independently generated evaluation episodes for the imitation method. Do not collect its training demonstrations on evaluation resets, choose it using the already inspected 200-pose flatness set and then call that score untouched, or select the best of three students and report only that one.
- Declare the final checkpoint-selection rule before the final test. Reserve a new test set for the locked imitation/PPO protocol; repeated adaptive use turns it into validation for later choices.
- The first imitation scope remains **±4 cm, zero yaw, easy start**. Wider positions, yaw and the original higher/more distant ready pose remain separate extensions after closed-loop competence is measured.
- Three student seeds on a shared fixed teacher dataset assess student-training variability conditional on that dataset. They do not measure all variability of teacher data collection or establish that the entire RL curriculum has converged across three independent original seeds.
- If the cloned policy fails despite low validation loss, inspect distribution shift and compounding action errors before assuming that more supervised epochs or a larger GPU will fix it.

### 17.5 Outstanding hardware question and current next actions

The GPU comparison **62738661** remains **unknown beyond its last shown pending `Priority` state**. No A100 speedup or failure is inferred from the passage of time. The completed CPU benchmarks still support useful parallel speed scaling, with the earlier caveats about trajectory length, GAE, accounting and learned quality. Hardware selection remains separate from the change of learning method.

Immediate actions are therefore:

1. Preserve the completed continuation data and strongest checkpoint pairs; use the full histories in plots and the report.
2. Prepare and locally validate independent expert collection, episode-split imitation and closed-loop evaluation with the unchanged student interface.
3. Run a small, inspectable VSC method check before a large three-seed student experiment. Keep artifact paths, counts and source hashes explicit.
4. Check the existing GPU job separately, without duplicating or assuming completion.
5. Update the reproducible protocol and report with the cancelled coach-meeting status, the lack of sustained continuation improvement and the new method's different supervision and data budget.

The project still has a working learned two-cube-stack milestone. The reason for the method change is evidence that further budget and the tested local interventions have not reliably addressed the remaining seed-dependent precision/generalization failures—not a claim that pure PPO cannot solve the task in principle.

## 18. VSC behavior-cloning baseline: expert success did not transfer to the students

**Evidence update after the supplied VSC collection and student-training logs.** This section records a completed, distinct demonstration-assisted baseline. It supersedes the prospective statements in section 17 that no VSC imitation result had yet been supplied. The numerical results below come from the user's pasted VSC logs; complete dataset/model/run artifacts have not yet been confirmed as archived or pushed to Git. Earlier PPO, ablation and expert results remain unchanged.

### 18.1 Independent expert corpus completed successfully

Collection job **62740340** completed with exit **0:0** in **33 seconds**. It collected **200/200 successful expert episodes**, all using the verified **placed** branch, for **20,958 simulator steps/action-state pairs**. The corpus directory is:

```text
runs/demonstrations/stack4cm-62740340
```

This corpus uses the independently sampled ±4 cm XY, zero-yaw, easy-ready-pose setup declared in `docs/imitation-baseline.md`. The collector records raw pre-step observations and expert actions, resets the expert each episode, preserves episode IDs/poses/outcomes and excludes development-set/nominal resets. Phase labels are diagnostic metadata only, not student inputs. The collection policy is the scripted controller; no student success is implied by its 200/200 outcome.

The **20,958 collection interactions count toward the demonstration-assisted method's data cost**. They must not be hidden behind a saved PPO counter of zero. The three students share this one corpus; they are not trained on three independently collected expert datasets.

### 18.2 Three fresh students completed the fixed baseline protocol

Student array **62740395** completed with exit **0:0** for seeds **0, 1 and 2**. Each trained a fresh actor for **40 epochs**, **2,640 actor optimizer updates**. The declared protocol uses complete-episode 80/20 train/held-out splitting, training-split-only observation normalization frozen afterward, a 51-value observation and four EE/gripper outputs, raw actor-mean MSE against expert actions, Adam learning rate 0.001 and batch size 256. No expert phase, timer or latched waypoint is provided as a student feature.

No PPO interaction updates, teacher fallback, corrective expert interventions or DAgger were used in the closed-loop student evaluation. The supervised actor MSE does not train the PPO critic or Gaussian exploration variance. Their initialized values must not be described as learned value/exploration models.

| Student seed | Scheduled job elapsed | Reported fitting time | Training action MSE | Held-out-episode action MSE | Closed-loop stable stacks |
|---|---:|---:|---:|---:|---:|
| 0 | 46 s | 3.75 s | 0.0037632075 | 0.0041366594 | **1/50 (2%)** |
| 1 | 40 s | 3.69 s | 0.0040185514 | 0.0042703606 | **6/50 (12%)** |
| 2 | 38 s | 3.87 s | 0.0039173531 | 0.0043606788 | **6/50 (12%)** |

Scheduled elapsed time includes interpreter/software setup, saving and policy evaluation; the roughly four-second fitting measurements are not the full end-to-end job time or a claim about VSC billing. The small MSE values measure action prediction on held-out expert trajectories, not physical position error in meters or evidence of successful stable stacking.

### 18.3 Closed-loop performance contradicts a simple “imitate the successful expert” solution

All three student policies reported **100% grasp rate** on the 50 development episodes, but most episodes did not complete the stable released-stack objective:

| Seed | Mean maximum stage | Mean episodic return | Environment failure flags | Stack success |
|---|---:|---:|---:|---:|
| 0 | 2.24 | approximately −209.694 | 1 | 2% |
| 1 | 2.34 | approximately −201.315 | 1 | 12% |
| 2 | 2.18 | approximately −199.120 | 0 | 12% |

An environment failure flag denotes an explicit failure condition and is separate from unsuccessful episodes that simply reach the 300-step time limit. A 100% grasp rate does not mean every grasp was centered, stable or maintained; low average action MSE does not guarantee correct sequencing over a complete trajectory. Mean maximum stage around 2.2–2.3 is consistent with many episodes reaching lift/carry without reliable final stacking, but it does not by itself identify the causal failure mechanism.

**Observed:** the expert successfully generated the corpus; the students fit its action labels with similar held-out MSE; their own closed-loop stacking is poor. Therefore **behavior cloning alone is inadequate under this corpus, interface, actor and training budget**. Do not report the expert's 200/200 as a demonstration of student mastery, or claim that demonstrating feasibility makes learning the policy straightforward.

This is not an equal-budget proof that pure PPO is universally superior: the methods have different training histories and data costs. The previous pure-PPO stacking results remain valid but separate. Shared-corpus student seeds characterize initialization/optimization variability conditional on this corpus, not all demonstration-collection variability.

### 18.4 Unresolved explanations: measure before changing the method again

Several hypotheses remain plausible, not established:

- **Compounding action error and distribution shift:** a small student deviation may move it away from expert states, where later predictions become less useful. Held-out expert-state MSE does not measure that closed-loop shift.
- **Stateful teacher ambiguity:** the scripted expert has phases, timers and latched waypoints. Similar visible 51-state observations could have different teacher actions at a phase transition; a memoryless student might average them. This requires actual observation/action/phase inspection rather than assuming every phase variable must be added to the student.
- **Stage-specific prediction quality:** a small all-step MSE may hide errors around closing, carrying, release or retreat, especially if some actions/phases dominate the dataset. Per-action and per-phase diagnostic error should be distinguished from adding phase as a deployable input.
- **Execution quality after grasp:** tilted grasps, carry/placement offsets, loss during transport or insufficient release/settling may still be present. Grasp-rate and mean-stage aggregates cannot distinguish them.

None of these hypotheses is proven by the three final success rates. There is no supplied trajectory evidence yet that identifies a single student bottleneck. No claim is made that more epochs, a larger GPU, recurrent memory, additional observations or immediate PPO fine-tuning will solve it.

### 18.5 Next gate: inspect complete student trajectories before PPO

1. **Preserve complete artifacts:** corpus metadata/hashes, episode split, raw demonstrations, actor and normalizer pairs, final training/held-out losses, per-action errors, all 50 closed-loop per-pose records, configs, summaries and source code revision. Push suitable lightweight summaries; keep large source artifacts safely on VSC. At present only the pasted results are available as reported research evidence in this update.
2. **Inspect complete closed-loop student episodes on the existing 50 development poses**, with success/failure and stage history. Record actions, contacts, centering, cube tilt, carry alignment, opening, release and settling instead of relying only on the final stage.
3. **Compare the student with the scripted expert on corresponding resets** and identify where their trajectories/action sequences diverge. Use teacher phase labels diagnostically to inspect transitions and possible hidden-state ambiguity; do not leak those labels into the current student's input or apply teacher corrections during an evaluation presented as student-only.
4. **Choose the next intervention from that evidence.** Additional PPO fine-tuning, corrective demonstrations, memory or changed input/reward design would each require an explicitly declared method and budget. Do not automatically add PPO, extend the 40 epochs or widen spawn/yaw now.
5. **Maintain evaluation discipline:** this is the already-used 50-pose development set, not an untouched final test. Reserve a fresh final set only after the next protocol and selection rule are locked. Preserve all three students, not just the 12% ones.

This list is the **next proposed diagnostic work**, not a claim that additional trajectory instrumentation or student/PPO jobs have already been launched. No future VSC training submission or performance is established by this journal entry.

### 18.6 Current scope and hardware status

The learned task remains a two-cube stable released stack, with the initial imitation baseline restricted to easy-start ±4 cm and zero yaw. Wide positions, rotations and the original ready pose remain unresolved; the three-seed cloning result does not improve those claims. The cancelled coach meeting creates no dependency for proceeding, but the report still needs these negative results and the distinct supervision/data costs.

A100 timing job **62738661** remains **unknown beyond the last supplied pending `Priority` state**. No result is inferred from time passing. Student fitting already took only about four seconds per seed; the observed failure is not evidence that larger hardware or more parallel jobs would by itself solve behavior quality. Hardware benchmarking and method diagnosis remain separate.

## 19. Imitation trajectory audit: precise centring, then the cube slips during carry

Audit job **62740635** (archive `results/imitation-62740395-audit-62740635/`, commit `82d59e1`) re-ran the three final imitation students on the same 50 development poses with frozen statistics and reproduced their saved per-pose results exactly (1/50, 6/50, 6/50). The numbers below come from its `teacher-action-errors.json`, `policy-audit/report.json` and `policy-audit/traces.csv`. Where a value is my reconstruction from the per-step traces rather than a field the audit wrote, it is labelled as such.

### 19.1 Centring is solved by imitation

At the first close command the median offset along the finger-closing axis is **0.6–0.9 mm** in successes and failures alike (seed 0: 0.84 / 0.57 mm; seed 1: 0.69 / 0.87 mm; seed 2: 0.64 / 0.59 mm). The PPO policies in section 15.1 were 1.9–3.2 mm in successes and 10–13 mm in failures. Imitation fixed the PPO weakness, so the imitation failures are a different problem.

### 19.2 Failures happen after lift, mostly mid-carry with an almost flat cube

| Seed | Successes | Failed episodes that lifted | Lost grasp after lift (audit flag) | Median step lost* | Tilt when lost* | Cube height when lost* | Distance to goal when lost* |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1/50 | 49/49 | 48 | 83 | 1.2° | 5.8 cm | 7.5 cm |
| 1 | 6/50 | 38/44 | 36 | 55 | 0.7° | 4.0 cm | 9.5 cm |
| 2 | 6/50 | 39/44 | 38 | 106 | 0.8° | 12.5 cm | 9.7 cm |

\*My reconstruction from `traces.csv`: the first step after lift at which the cube is neither grasped nor supported. Medians over failed episodes.

The cube is lost in the air, several centimetres from the target and almost flat. It is dropping out of the hand, not being tipped over or mis-placed. Placement and release (`ever_supported_aligned` 10/11/2 failures) are rarely reached at all.

### 19.3 Teacher-data errors: the gripper sign is always right, the vertical command around close/lift is not

- Gripper sign agreement with the expert is perfect: 0 wrong-sign predictions on 16,759 training and 4,199 held-out transitions (one each in two seed-2 phases).
- The largest error is the vertical command (dz) in the **lift** phase (MSE 0.035–0.039, 95th-percentile absolute error 0.61–0.65) and the **close** phase (MSE about 0.021–0.022). The close-phase dz bias is positive (+0.02 to +0.07): the students start moving up while the expert is still waiting with the gripper closing.
- Reconstruction from traces: the students begin moving up a median **2–6 steps** after their first close command. The expert's close phase requires at least 8 steps with both pad contacts. That wait is driven by a step counter the memoryless student cannot observe (section 18.4, "stateful teacher ambiguity").

### 19.4 After lift the gripper command drifts away from fully closed

Reconstruction from traces, failed episodes, median raw gripper command aligned on the lift step (expert: −1 throughout carry):

| Seed | lift | +20 | +40 | +60 | +80 |
|---|---:|---:|---:|---:|---:|
| 0 | −1.00 | −0.90 | −0.89 | −0.86 | −0.80 |
| 1 | −0.67 | −0.95 | −0.86 | −0.58 | −0.12 |
| 2 | −1.00 | −0.94 | −0.99 | −0.75 | −0.67 |

The command maps to a finger-opening target (opening = (a + 1)/2), so a weaker command means a smaller squeeze on the 4 cm cube. Every failed episode that lifted rose above −0.5 at some point after lift, a median of 21 / 9 / 53 steps after lifting. Successful episodes also cross −0.5, but mostly about 45 steps after lifting, at their intended release. This is consistent with weakening grip causing the slips, but does not prove it.

### 19.5 Observation scaling makes a tiny tilt look extreme

The students' normalizer was estimated from expert data only (section 18.2). The expert keeps the cube perfectly flat, so the cube-orientation inputs barely vary there: quaternion standard deviations 1.7×10⁻⁴ (w) and 6.5×10⁻⁴ (x). About **0.75° of roll** already reaches the ±10 normalization clip. Clipped inputs on student rollouts compared with expert data:

| Input | Expert data (rows clipped) | Student seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|---:|
| cube quaternion w / x / y / z | 0–0.4% | 36 / 28 / 28 / 15% | 21 / 26 / 12 / 5% | 20 / 26 / 8 / 3% |
| cube angular velocity x | 0% | 15% | 15% | 14% |
| wrist joint angle (arm_qpos[3]) | 0.1% | 12% | 15% | 24% |

Order of events (reconstruction, medians): lift at step 34–41, first tilt > 1° at step 50–53, grasp lost at step 55–106. A slightly tilted cube therefore puts the student into inputs pinned at ±10 that never occurred in training, and its later commands, gripper included, are unconstrained there. This is the plausible mechanism, but correlation in these traces is not proof of cause. Note that the same check on the PPO policies (section 13) did not find this: their normalizer was estimated from their own exploratory, tilted experience.

### 19.6 Why not simply train longer

Losses were still falling at epoch 40, so a longer fit was considered. It is not the first test, because:

- training error is already low (about 0.004) while closed-loop success is 2–12%;
- the failure occurs in states the expert data does not contain, and more epochs on the same data add none of them;
- section 18.4 already warns that more epochs alone may not fix a closed-loop failure.

A longer fit stays available as a later single-factor comparison.

### 19.7 Next experiment: one paired evaluation-time diagnostic, then one training change

**Step 1, no training (ready to submit):** `sbatch evaluate-gripper-snap.slurm 62740395`

- Same three final students, same frozen normalizers, same 50 poses, deterministic actor mean.
- Two conditions per pose: **control** (unchanged output; must reproduce `evaluation.json` per pose or the job stops) and **snapped** (gripper command replaced by +1 if ≥ 0, else −1; dx, dy, dz untouched).
- Records per-pose results, discordant counts and exact McNemar p-values, the fraction of steps with weak raw gripper commands, and SHA-256 hashes. Writes `results/imitation-62740395-gripper-snap-JOB/seed{0,1,2}.json` and never overwrites. One CPU, about 1–2 minutes per seed.
- **Pre-declared reading:**
    - If snapped beats control with favourable discordant pairs on at least 2 of 3 seeds, the weakening grip is a contributing cause. The fix then belongs in training, for example treating the gripper as a binary output, and is declared as a new method version. Snapping at evaluation time is not reported as the method.
    - If there is no improvement, the gripper drift is a symptom. Go to step 2.
- This is evaluation-time post-processing on the already-used development set. It is a diagnostic, not a new policy or an untouched test.

**Step 2, one training change:** refit the three students with a **minimum standard deviation per input** in the frozen normalizer, or orientation inputs in physical units, so that a 1° tilt stays within the trained input range. Keep corpus, split, network, 40 epochs and evaluation identical. Each fit takes about 4 seconds.

**Afterwards, only one at a time:** expert labelling of student-visited states (DAgger-style, needs care because the expert is stateful), PPO fine-tuning from the imitation actor, or a longer fit. Each is a separately declared protocol with its own budget.

Local engineering check of step 1: unit tests pass (`project-files/tests/test_gripper_snap.py`). The full 50-pose run on the untrained local smoke checkpoint reproduced its saved per-pose evaluation and finished in about 30 s. That checks the code path only and is not research evidence.

### 19.8 Gripper-snap result: no meaningful effect (measured)

Job **62741516** completed with exit 0:0 in 2 min 1 s. Every control run reproduced its saved per-pose evaluation.

| Seed | Control | Snapped | Control fail → snapped success | Control success → snapped fail | Exact McNemar p |
|---|---:|---:|---:|---:|---:|
| 0 | 1/50 | 3/50 | 3 | 1 | 0.63 |
| 1 | 6/50 | 7/50 | 5 | 4 | 1.0 |
| 2 | 6/50 | 7/50 | 4 | 3 | 1.0 |
| Pooled | 13/150 | 17/150 | 12 | 8 | ≈ 0.50 |

Grasp rate stays 100% and mean maximum stage is unchanged (2.20–2.32).

**Reading:** the rule in 19.7 is literally met, because discordant pairs favour snapping on all three seeds. But the gain is one or two poses per seed, the discordant pairs run both ways almost equally, and success stays at or below 14%. The rule should have required a minimum effect size as well as a direction. Under any sensible threshold, **the weakening gripper command is not the main cause**; it is most likely a symptom of the student being outside its trained input range. Snapping is not adopted. Proceed to step 2.

### 19.9 Step 2 declared: imitation with a physical floor on input spreads

**One change** compared with the baseline students of job 62740395: after the normalizer is fitted on the training episodes, each input's standard deviation is raised to at least a small physical floor, then frozen as before (`train_bc.py --obs-std-floor physical`, launcher `train-bc-stdfloor.slurm`). The floors were chosen so that only near-constant inputs change. On the VSC corpus these are the four cube-quaternion components, two cube angular velocities, the three fixed target-position components, the wrist joint angle and two joint leads (13 of 51 inputs).

- Every other input keeps its fitted statistics, including the centring signals (pinch-to-cube, pinch lead).
- With the 0.02 quaternion floor, the ±10 clip sits near 23° of tilt instead of under 1°.
- The actual changed inputs and their fitted spreads are written to each run's `metadata.json`.

**Unchanged:** corpus 62740340, episode split, network 64×64, seeds 0/1/2 (so the same initial weights and minibatch order), Adam 0.001, batch 256, 40 epochs, deterministic final-policy evaluation on the same 50 development poses. No PPO, no checkpoint selection, no teacher correction.

**Comparison:** paired by seed and pose against the baseline students (1/50, 6/50, 6/50). Report per-seed and pooled discordant counts with exact McNemar p-values. Then run `audit-imitation.slurm` on the new job to check whether orientation clipping and mid-carry grasp loss actually fell.

**Pre-declared reading:** count it as an improvement only if pooled successes rise by at least 10 of 150 with favourable discordant pairs on at least 2 of 3 seeds. Anything smaller is "no clear effect". This is still the reused development set; a fresh untouched set is needed for any final claim.

**Local engineering check:** unit tests pass (`test_std_floor.py`, together with `test_gripper_snap.py` and `test_bc.py`). A 2-epoch floored fit on the local 10-episode smoke corpus completed. It raised 12 inputs there (the same groups), and the saved normalizer contains the floored spreads while pinch-to-cube is untouched. That checks the pipeline only and is not research evidence.

**To run on VSC:**

```bash
git pull --ff-only origin improving
sbatch train-bc-stdfloor.slurm runs/demonstrations/stack4cm-62740340
```

### 19.10 Input-spread floor: negative result (measured)

Training job **62741645** (exit 0:0, 42–52 s per seed) applied the floor to the same 12 inputs on all three seeds: wrist joint angle, four cube-quaternion components, two cube angular velocities, three target-position components and two joint leads. Audit **62741648** reproduced every per-pose result.

| Seed | Baseline (62740395) | With floor (62741645) | Mean max stage, floor |
|---|---:|---:|---:|
| 0 | 1/50 | 0/50 | 2.26 |
| 1 | 6/50 | 0/50 | 2.06 |
| 2 | 6/50 | 2/50 | 2.42 |
| Pooled | 13/150 | 2/150 | |

By the reading declared in 19.9 this is **not an improvement; it is a clear decrease**. Grasp rate stays 100%. In seed 2, grasp loss after lift is almost unchanged (36 of 48 failures vs 38 of 44), although more episodes now reach a supported, aligned state (18 vs 2).

**Interpretation:** removing the extreme orientation inputs did not stop the mid-carry losses. The clipping in 19.5 was most likely a side effect of the failure, not its cause. The floor is not adopted. The full audit archive is `results/imitation-62741645-audit-62741648/`.

### 19.11 Expert compared with students on the same 50 poses (local, descriptive)

The scripted expert was replayed locally on the 50 development poses (50/50 successes) and compared with the baseline students' saved traces. "Lift" means the first upward command (dz > 0.3) after the first close command. "Held" means the stretch after the cube first rises 1 cm while it stays grasped.

| Measure (median) | Expert | Student 0 | Student 1 | Student 2 |
|---|---:|---:|---:|---:|
| Steps from close command to lift | 8 (always) | 3 | 6 | 2 |
| Both pads touching at lift | 50/50 | < half | ≥ half | < half |
| Finger opening at lift | 0.604 | 0.631 | 0.605 | 0.706 |
| Steps held after lift | 55 (to placement) | 44 | 29 | 52 |
| Peak cube speed / tilt while held | 0.53 m/s / 1.6° | 0.52 / 1.7° | 0.51 / 1.5° | 0.52 / 1.8° |
| Steps with only one pad touching while held | 2% | 6% | 4% | 4% |
| Mean commanded xy speed while held | 0.22 | 0.36 | 0.36 | 0.31 |

- The carry is **not more violent** than the expert's: peak cube speed and tilt match.
- The clearest difference is **lifting before the grasp has formed**. The expert always waits exactly 8 steps, decided by a step counter the student cannot see, and lifts with both pads touching. Students 0 and 2 typically lift after 2–3 steps, often with the fingers still opening wider than the cube.
- However, within each seed, successful and failed episodes do not differ clearly in this timing (19.3). Early lifting is therefore a demonstrated imitation error, but not yet shown to be the cause of the slips.

### 19.12 Where the imitation track stands

Three single-factor tests on the imitation students give no usable improvement:

1. the baseline itself: 13/150;
2. gripper snapping: 17/150, no clear effect;
3. the input-spread floor: 2/150, worse.

The consistent picture is a **memoryless student copying a stateful teacher**. The expert's phase, timers and latched waypoints decide its actions, and the student cannot observe them, so it averages conflicting targets at phase boundaries (close → lift, carry → lower → release). More data from the same teacher, longer training or input rescaling do not remove that ambiguity.

**Options for the next declared step (choose one):**

- **A. Expert-initialised PPO.** Start PPO from a baseline imitation student, keeping its sub-millimetre centring, and let the reward correct the grasp-and-hold timing. Needs a small initial action noise and a short critic warm-up so the first updates do not erase the imitation behaviour. Compare against the pure-PPO controls on equal PPO interactions, plus the stated demonstration cost.
- **B. Make the teacher observable, then relabel (DAgger-style).** Rewrite the expert's phase decisions so they depend only on what the student observes, for example lift when both pads touch and the fingers have stopped closing, instead of after 8 steps. Re-verify it on 200 poses, then let it label the states the student actually visits.
- **C. Stop here** and report imitation as a diagnosed negative baseline beside the pure-PPO results.

## 20. Why ±1–3 cm was easy and ±4 cm is not: the gripper did the centring

### 20.1 Measured: how far off-centre a blind grasp still works

Local test (`blind_grasp.py`, same environment and config as the ±4 cm runs). The hand descends straight down from the ready pose, which sits above the nominal cube position. It makes **no sideways correction at all**, then closes for 8 steps and lifts 6 cm. Only the cube's starting offset changes.

| Cube offset | Result |
|---|---|
| Y (finger-closing axis) 0–1.5 cm | grasped, lifted, flat (tilt ≤ 0.3°); the closing fingers push the cube to the centre |
| Y 1.8 cm | lifted but tilted 37° |
| Y ≥ 2.0 cm | missed: a finger lands on the cube |
| X (along the fingers) 0–3 cm | grasped and lifted flat; the cube just sits off-centre along the finger |
| X 4 cm | missed |

**Consequence for the curriculum:**

- **±1 cm:** every pose can be stacked without any lateral correction.
- **±2 cm:** needs at most about 0.5 cm of Y correction.
- **±3 cm:** needs at most about 1.5 cm.
- **±4 cm:** needs up to 2.5 cm of accurate Y correction, and X correction matters for the first time.

The parallel gripper's self-centring hides imprecision up to about ±1.5 cm in Y and ±3 cm in X. Each earlier stage therefore needed only a little more correction than the last, and coarse, saturated (bang-bang) motion was enough. At ±4 cm the policy has to **actually centre** before closing.

This matches the measured success pattern: seed 0 succeeds 95% for |Y| < 1.9 cm, 73% for 1.9–3 cm and 20% above 3 cm (15.1). It also matches the precision audit (15.1, 15.4) and the near-zero reward for centring (15.4). The broad target (±10 cm Y, ±45° yaw, where clearance falls to 0.63 cm) needs centring even more. The current curriculum never forced the policy to learn it.

### 20.2 Source-code check

No bug was found that explains the ±4 cm wall:

- the environment, kinematics and reward behave as designed;
- the scripted expert stacks 50/50 on the same poses;
- the blind-grasp test agrees with the gripper geometry (6.9 cm open gap, 4 cm cube).

Three smaller issues were confirmed:

1. **Failure cost cap.** A failure termination costs `min(remaining steps + 1, 100)`. With more than about 120 steps left at stage-0/1 rewards (−0.6 to −0.85 per step), pushing the cube out of reach is *cheaper* than playing on. This contradicts the comment in `stacking_env.py`. It is not exploited in practice: 0–2 failure terminations per 50-pose evaluation, because the 8 cm margin is hard to reach. Fix before longer or wider training: penalty = remaining steps (no cap).
2. **Checkpoint selection on the evaluation poses.** "Best" checkpoints are chosen on the same 50 poses they are scored on, so best scores are optimistic. Final-checkpoint and reserved-set results are the honest numbers (already the convention since section 16).
3. **Reward does not pay for centring.** Centring is worth about 0.008 per step against at least 0.167 for any grasp (15.4). This is a design gap, not a bug, and it is the main reason PPO has no pressure to learn what ±4 cm newly requires.

### 20.3 What comparable work does

- **Residual RL on a scripted controller** (Silver et al. 2018; Johannink et al. 2019): learn a correction added to a good but imperfect hand-designed controller. It reliably improves on the controller in MuJoCo manipulation tasks, with far fewer samples than learning from scratch.
- **RL with demonstrations** (Nair et al. 2018, six-block stacking; Rajeswaran et al. 2018, DAPG):
    - initialise from imitation;
    - keep an imitation loss on the demonstrations during RL, decaying over time, so fine-tuning does not erase the demonstrated skill;
    - optionally start training episodes from states along the demonstrations.
- **Reverse curricula from demonstration states** (Florensa et al. 2017; RFCL 2024): begin episodes near success, for example with the cube already centred between the fingers, then move the start back.
- **Imitation that survives drift:** DART (Laskey et al. 2017) records demonstrations while noise perturbs the expert, so the data contains recoveries. ACT, the ALOHA policy (Zhao et al. 2023), predicts chunks of future actions, which handles timing that depends on history, like the expert's 8-step wait.

### 20.4 Decision

The two methods fail in complementary places:

- pure PPO reaches and holds the cube but **does not centre** (10–13 mm off in failures);
- imitation **centres to under 1 mm** but does not hold the cube through the carry.

The single next experiment should combine them rather than tune either further. **Imitation-initialised PPO with a retained imitation loss** (DAPG-style):

- start from the baseline imitation students (62740395);
- small initial action noise, a short critic warm-up, and a decaying behaviour-cloning term on the demonstrations;
- ±4 cm, original reward;
- compared with the pure-PPO controls at equal PPO interactions, with the 20,958-transition demonstration cost reported.

Fallback if it does not beat the PPO controls: residual RL on the scripted expert, reported as a separate, explicitly disclosed method.

## 21. Declared experiment: PPO fine-tuning from the imitation students

**Purpose:** combine imitation's sub-millimetre centring with PPO's ability to learn grasp timing and holding from the reward (section 20.4).

**Method** (`project-files/agents/train_ppo_from_bc.py`, launcher `train-ppo-from-bc.slurm`):

| Element | Setting |
|---|---|
| Start | actor of baseline imitation student `stack-bc-62740395_<seed>`, seeds 0/1/2 (1/50, 6/50, 6/50 at start) |
| Input normalization | the student's own statistics, **frozen** throughout (PPO controls update theirs) |
| Initial action noise | standard deviation 0.3 per action (learned afterwards, as in PPO) |
| Critic warm-up | first 10 rollouts (20,480 interactions) train only the value network; the run checks that actor and noise are unchanged |
| Imitation loss | after warm-up each PPO minibatch adds `1.0 × 0.99^k × MSE` on 256 random training-split demonstration transitions; k counts post-warm-up rollouts (half-life about 69 rollouts ≈ 141k interactions; about 0.007 by the end) |
| PPO | unchanged from the student config, identical to the ±4 cm controls: 4 workers, n_steps 512, batch 256, 10 epochs, lr 3e-4, entropy 0.01, target KL 0.02, clip 0.2 |
| Task | original reward, ±4 cm, zero yaw, easy ready pose, 300 steps |
| Budget | 1,024,000 interactions per seed including warm-up, plus the 20,958-transition demonstration corpus |
| Evaluation | every 50k on the 50 development poses; final checkpoint is primary |

**Built-in check:** before any update the run evaluates its policy and must reproduce the student's per-pose results, otherwise it stops (`INITIAL_SUCCESSES`, `REPRODUCED` in the log).

**Comparison and reading (pre-declared):**

- **vs. its own starting student:** paired per pose, per seed. Any meaningful gain shows RL fixes what imitation could not.
- **vs. pure-PPO ±4 cm controls:** final 72% (seed 0) and 92% (seed 2) after 1,024,000 interactions on top of a multi-million-step curriculum. PPO-from-imitation counts as **better** if at least 2 of 3 seeds reach ≥ 80% final success with no curriculum. Within 10 points of the controls counts as **comparable**; lower is **worse**.
- **Mechanism checks:** first-close centring offset stays near 1 mm; grasp loss after lift falls.
- **Limits:** this is still the development set. A method that looks better is then checked on a fresh, never-used ±4 cm pose set before any claim. Then it is tried on wider ranges, where centring matters most.

**Local engineering check:**

- 1,024- and 1,536-step smoke runs on the 10-episode local corpus, with dummy and subprocess workers.
- The initial policy reproduced the student. During warm-up, KL ≈ 0 and the noise standard deviation stayed exactly 0.3. The imitation coefficient started at 1.0 and decayed. All artifacts were written.
- This checks the code path only and is not research evidence.

**To run on VSC:**

```bash
git pull --ff-only origin improving
sbatch train-ppo-from-bc.slurm 62740395
```

### 21.1 Result: PPO from imitation succeeds on all three seeds (development set, measured)

Job **62741759** completed with exit 0:0 for all seeds (17 min 5 s, 23 min 20 s and 17 min 9 s wall time). Every run first reproduced its student exactly (1/50, 6/50, 6/50).

Success on the 50 development poses (final checkpoint in bold):

| Interactions | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|
| 50k | 16% | 2% | 12% |
| 250k | 4% | 0% | 0% |
| 450k | 0% | 2% | 4% |
| 500k | 0% | 26% | 32% |
| 650k | 0% | 70% | 72% |
| 800k | 6% | 90% | 96% |
| 850k | 50% | 92% | 100% |
| 950k | 64% | 94% | 94% |
| **1,024k (final)** | **74%** | **98%** | **96%** |

Mean maximum stage at the end: 3.56, 3.98 and 3.94.

**Pattern:**

1. Through about 450k interactions, success falls to around 0%, while the imitation loss decays (coefficient about 0.25 at 300k).
2. Seeds 1 and 2 then rise steeply from about 500k, and seed 0 from about 850k.
3. Seed 0 is still rising at the end.

**Against the pre-declared reading (section 21):** 2 of 3 seeds finish at or above 80% (98%, 96%), and the third (74%) is within 10 points. This is **better** by the declared rule.

Compared with pure PPO:

- pure-PPO ±4 cm finals were 72% and 92% after the same 1,024,000 interactions, on top of a multi-million-interaction ±1/2/3 cm curriculum;
- the earlier pure-PPO seed 1 never learned stacking (0/50 at ±1 cm), whereas all three imitation-initialised seeds did;
- here each seed used 1,024,000 interactions plus the shared 20,958-transition demonstration corpus, and no curriculum.

**Limits:**

- These are development poses used for monitoring. No checkpoint was selected; the final checkpoints are reported.
- Untouched-test performance is measured next (section 22).
- The temporary collapse before the rise means the schedule (imitation-loss decay, warm-up, noise) is not tuned. That collapse is a finding to report, not hide.

## 22. Untouched test of final checkpoints

**Test set:** `project-files/evaluation/stack_test_4cm_v1.json`, 200 poses, ±4 cm XY, zero yaw, generator seed **20261190**.

- That seed has not been used for any other pose set, demonstration corpus or split. Seed 20261118 was tried first, discarded unused because it had generated the ±1 cm set, and the file was regenerated.
- 51 of the 200 poses have |Y| > 3 cm, where pure PPO was weakest.

**Models (final checkpoints only, no selection):**

- PPO-from-imitation seeds 0/1/2 (job 62741759);
- the two latest pure-PPO finals (original-reward continuations, job 62738758: 70% / 84% on development poses).

All are scored on identical poses, so comparisons are paired.

**Outputs** (`evaluate-final-test.slurm`, `project-files/scripts/evaluate_final_test.py`):

- per-run success with Wilson 95% intervals;
- success by closing-axis offset band (|Y| < 1.5, 1.5–3, > 3 cm);
- pairwise exact McNemar tests.

A second, descriptive pass scores the same models zero-shot on the wide position set (X ±5, Y ±10 cm, 50 poses), which no model was trained on.

**Use rule:** this 200-pose set is used once for this locked comparison. After any further tuning it is no longer untouched.

### 22.1 Result: PPO from imitation beats pure PPO on untouched poses (measured)

Job **62742200** completed with exit 0:0 in 3 min 33 s. The archive is `results/final-test-62742200/`. All checkpoints are final; none was selected.

**Untouched ±4 cm test, 200 poses:**

| Model | Success | Wilson 95% CI | \|Y\| < 1.5 cm | 1.5–3 cm | **> 3 cm** |
|---|---:|---|---:|---:|---:|
| PPO from imitation, seed 0 | 145/200 (72.5%) | 65.9–78.2% | 54/67 | 55/82 | 36/51 |
| PPO from imitation, seed 1 | **190/200 (95.0%)** | 91.0–97.3% | 65/67 | 79/82 | 46/51 |
| PPO from imitation, seed 2 | **192/200 (96.0%)** | 92.3–98.0% | 67/67 | 79/82 | 46/51 |
| Pure PPO, seed 0 | 138/200 (69.0%) | 62.3–75.0% | 60/67 | 58/82 | 20/51 |
| Pure PPO, seed 2 | 166/200 (83.0%) | 77.2–87.6% | 64/67 | 68/82 | 34/51 |

Pooled over seeds:

- **PPO from imitation: 527/600 (87.8%)**, three seeds and no curriculum;
- **pure PPO: 304/400 (76.0%)**, two selected seeds after the full curriculum;
- at |Y| > 3 cm, where centring is needed: **128/153 (84%) vs 54/102 (53%)**;
- every one of the 200 poses is solved by at least one imitation-initialised seed; 17 poses are solved by neither pure-PPO policy.

**Paired comparisons** (exact McNemar, same poses; counts are poses won only by the first / only by the second):

| Comparison | Only first | Only second | p |
|---|---:|---:|---:|
| from-imitation s1 vs pure s2 | 30 | 6 | 7×10⁻⁵ |
| from-imitation s2 vs pure s2 | 33 | 7 | 4×10⁻⁵ |
| from-imitation s1 / s2 vs pure s0 | 57 / 58 | 5 / 4 | < 10⁻¹¹ |
| from-imitation s0 vs pure s0 | 41 | 34 | 0.49 |
| from-imitation s0 vs pure s2 | 27 | 48 | 0.02 (pure better) |

Seed 0 of the new method is the weak one. It is still rising at the end of training (section 21.1) and is not better than pure PPO on its own.

**Zero-shot wide position set** (X ±5, Y ±10 cm, 50 poses; no model trained there; descriptive):

| Model | Success | \|Y\| > 3 cm (up to 10 cm) |
|---|---:|---:|
| PPO from imitation, s0 / s1 / s2 | 19 / 23 / 30 of 50 (38 / 46 / 60%) | 7 / 7 / 16 of 34 |
| Pure PPO, s0 / s2 | 12 / 18 of 50 (24 / 36%) | 1 / 6 of 34 |

Pooled 72/150 (48%) vs 30/100 (30%). Far-offset poses: 30/102 vs 7/68.

**Conclusion:**

- On never-used poses, imitation-initialised PPO with a decaying imitation loss outperforms the pure-PPO pipeline. The gain is concentrated where precise centring matters (|Y| > 3 cm). It also needed only about 1M interactions per seed plus 20,958 demonstration transitions, versus a multi-stage curriculum.
- Two of three seeds are significantly better than both pure-PPO policies. The third is comparable to the weaker pure-PPO policy.
- It also transfers better to the wider, untrained range, although that is still far from solved (38–60%).

**What this does not establish:**

- robustness to cube rotation;
- the original ready pose;
- that the schedule settings are optimal; the temporary collapse at 200–450k suggests they are not.

The ±4 cm test set has now been used and is no longer untouched for later tuning.

**Next steps, in order:**

1. Extend the same method to the wide range: demonstrations at the wide range, then imitation, then PPO.
2. Add cube rotation.
3. Optionally try a smoother imitation-loss decay to avoid the mid-run collapse. Each is a separately declared run.

## 23. Declared experiment: the same method at the wide range (X ±5, Y ±10 cm)

**Why:** zero-shot, the ±4 cm models reach 48% (PPO from imitation) and 30% (pure PPO) at the wide range. They fail mostly beyond about 6 cm from the nominal pose, which they never trained on (22.1). The wide range is the project's position target.

**Expert check (local, measured):** on the 400 wide demonstration poses (seed 20261191) the scripted expert places every cube and stacks **396/400**.

- The 4 failures all have |Y| between 8.1 and 9.2 cm.
- In each, the expert grasps the cube slightly tilted at that reach and sets it down at about 6° tilt, against the 5° success limit. The cube stays there until the time limit.
- This is a limit of the scripted top-down grasp at far reach, not of the simulator or the time budget.

**Pipeline** (`run-wide-pipeline.sh` submits all four steps; each starts only after the previous one succeeds):

| Step | Launcher | Setting |
|---|---|---|
| 1. Demonstrations | `collect-demonstrations-wide.slurm` | 400 episodes, seed 20261191, `bc_stack_wide.yaml`; gate: ≥ 98% usable episodes |
| 2. Imitation | `train-bc-wide.slurm` | as before (64×64, 40 epochs, lr 0.001, batch 256, seeds 0/1/2) plus `--drop-failed-demos` |
| 3. PPO from imitation | `train-ppo-from-bc.slurm BC_JOB 2048000` | identical method to section 21, budget **2,048,000** per seed |
| 4. Untouched test | `evaluate-final-test-wide.slurm` | new 200-pose wide set, seed 20261192 (96 poses with \|Y\| > 5 cm, 39 with \|Y\| > 8 cm), final checkpoints only |

**Settings and data:**

- Every attempted episode stays in the corpus and its metadata. The excluded episode ids are written to each imitation run's metadata, and the PPO trainer reads the same flag.
- Development monitoring uses `position_only_v1.json` (50 wide poses, already examined).
- **Why 2,048,000:** the wide range is about three times the ±4 cm area, and the weakest ±4 cm seed was still improving at 1,024,000. This is fixed in advance, not adjusted after seeing curves.

**Comparison on the same 200 wide test poses:**

- the three wide-trained models;
- the three ±4 cm PPO-from-imitation models and the two pure-PPO finals, zero-shot.

Reported per model: success with Wilson intervals, success by distance band, and paired McNemar tests.

**Pre-declared reading:** the wide training counts as a success if at least 2 of 3 seeds reach ≥ 70% on the wide test and the gain over the ±4 cm models is concentrated beyond 6 cm. Expert reference: 99% (396/400).

**Local engineering check:**

- A 400-episode collection with the 98% gate gave 396/400 usable episodes, 45,399 transitions, about 32 s.
- A 2-epoch imitation fit excluded the 4 failed episodes: 317 training and 79 held-out episodes.
- A short PPO-from-imitation run reproduced its student first.
- All launchers pass `bash -n`; existing unit tests pass.
- This checks the code path only.

**To run on VSC:**

```bash
git pull --ff-only origin improving
bash run-wide-pipeline.sh
```

### 23.1 Result: wide-trained PPO from imitation stacks 98.5–99.5% on untouched wide poses (measured)

All four chained jobs completed with exit 0:0:

| Step | Job | Wall time |
|---|---|---|
| Expert demonstrations | 62743130 | 1 min 3 s |
| Imitation, seeds 0/1/2 | 62743131 | 44 / 40 / 37 s |
| PPO from imitation, 2,048,000 per seed | 62743132 | 41 min 51 s / 27 min 50 s / 26 min 29 s |
| Untouched wide test | 62743133 | 4 min 28 s |

**Untouched wide test:** 200 poses, X ±5, Y ±10 cm, zero yaw, seed 20261192. Final checkpoints only.

| Model | Trained on | Success | Wilson 95% CI | \|Y\| ≥ 3 cm (up to 10 cm) |
|---|---|---:|---|---:|
| **PPO from imitation, s0** | wide | **199/200 (99.5%)** | 97.2–99.9% | 144/145 |
| **PPO from imitation, s1** | wide | **199/200 (99.5%)** | 97.2–99.9% | 144/145 |
| **PPO from imitation, s2** | wide | **197/200 (98.5%)** | 95.7–99.5% | 142/145 |
| PPO from imitation, s0 / s1 / s2 | ±4 cm (zero-shot) | 78 / 94 / 126 of 200 (39 / 47 / 63%) | | 33 / 42 / 72 of 145 |
| Pure PPO, s0 / s2 | ±4 cm (zero-shot) | 56 / 77 of 200 (28 / 38.5%) | | 14 / 28 of 145 |

- All poses with |Y| < 3 cm (55) are solved by every wide-trained seed.
- Pooled, the wide-trained models solve **595/600 (99.2%)**. The scripted expert they learned from stacks 396/400 (99%) on its own wide demonstration poses, so the students match their teacher.
- The pre-declared bar (section 23: at least 2 of 3 seeds ≥ 70%, gain concentrated beyond 6 cm) is **far exceeded**.

**Correction to the printed band labels:** `evaluate_final_test.py` labelled its last band `abs_dy_3_4cm`. On the wide set that band actually covers 3 to 10 cm (145 poses), which is how it is reported above. The script now uses the bands 0–1.5, 1.5–3, 3–5, 5–8 and ≥ 8 cm; the counts were correct.

**What this establishes:** with zero cube yaw and the easy ready pose, the PPO-from-imitation recipe solves the project's full position target (X ±5, Y ±10 cm) almost perfectly on never-used poses.

- **Cost per seed:** 2,048,000 PPO interactions plus a shared corpus of 400 expert episodes. This is far less than the multi-stage pure-PPO curriculum, which plateaued at ±4 cm.
- **Not established:** cube rotation, the original or a random robot start pose, and physical variation (mass, friction, size).

**Next declared step:** cube rotation (yaw ±45°) at the wide range with the same pipeline. The expert stacked 20/20 with yaw ±45° in the original environment checks, and it never reads the cube orientation (section 12).

## 24. Declared experiment: both cubes in random positions

**Why:** until now only the picked-up cube was randomised. The target cube always stood at (0.08, 0.50) m and was a fixed body in the scene. This step randomises both cubes.

**Environment change** (`stacking_env.py`):

- **New settings:**
    - `target_xy_jitter` (default (0, 0), so the target stays fixed);
    - `min_cube_separation` (default 0.10 m between cube centres).
- **Moving the target:** it is still a static body, and its position is set at every reset (`body_pos` inside the reset context).
- **Start poses:** may now have 9 values, the movable pose followed by target x and y. Seven-value poses keep the target at `target_xyz`, as before.
- **Unchanged behaviour (verified):** replaying the expert on five ±4 cm test poses gives a bit-identical trajectory hash before and after the change. The environment test script and unit tests pass.
- **Supporting changes:**
    - the pose-set generator, demonstration collector and imitation data checks accept 9-value starts;
    - the collector rejects any demonstration start that coincides with a development start, comparing movable pose and target together.

**Task distribution:**

- picked-up cube: X ±5, Y ±10 cm around (0.20, 0.50);
- target cube: X ±4, Y ±10 cm around (0.08, 0.50);
- centres at least 10 cm apart;
- zero yaw, easy ready pose.

**Expert check (local, measured):**

- 196/200 on independent random starts (seed 1);
- 594/600 on the exact demonstration starts (seed 20261195);
- all failures were placed correctly but ended just over the 5° tilt limit (5.1–5.5°), as in section 23.

**Pipeline** (`run-both-pipeline.sh`):

| Step | Launcher | Setting |
|---|---|---|
| 1. Demonstrations | `collect-demonstrations-both.slurm` | 600 episodes, seed 20261195, `bc_stack_both.yaml`, gate ≥ 95% usable |
| 2. Imitation | `train-bc-wide.slurm` | unchanged protocol, failed demonstrations excluded from fitting |
| 3. PPO from imitation | `train-ppo-from-bc.slurm BC_JOB 3072000` | same method as sections 21 and 23, budget **3,072,000** per seed |
| 4. Untouched test | `evaluate-final-test-both.slurm` | `stack_test_both_v1.json`, 200 starts, seed 20261194 |

**Settings and data:**

- **Development monitoring:** `stack_dev_both_v1.json`, 50 starts, seed 20261193.
- **Why 3,072,000:** the target position adds two more varying inputs and different carry paths. The budget is fixed in advance, not adjusted after seeing curves.
- **Zero-shot baselines:** the wide fixed-target models (job 62743132) are also scored on the same test. They have only ever seen one target position, so they are expected to fail.

**Pre-declared reading:** success if at least 2 of 3 seeds reach ≥ 80% on the untouched both-random test. Expert reference: 98–99%.

**Local engineering check:**

- the full 600-episode collection: 594 usable, 68,930 transitions, about 1 min;
- a 2-epoch imitation fit excluding the 6 failed episodes: 475 training and 119 held-out episodes;
- a short PPO-from-imitation run that first reproduced its student.

This checks the code path only.

**To run on VSC:**

```bash
git pull --ff-only origin improving
bash run-both-pipeline.sh
```

### 24.1 Result: one seed solves both-random stacking, two do not yet (measured)

All four jobs completed with exit 0:0:

| Step | Job | Wall time |
|---|---|---|
| Demonstrations | 62745593 | 1 min 16 s |
| Imitation, seeds 0/1/2 | 62745594 | 46 / 51 / 49 s |
| PPO from imitation | 62745595 | 57 min 53 s / 49 min 16 s / 1 h 3 min 28 s |
| Untouched test | 62745596 | 6 min 34 s |

**Untouched both-random test** (`stack_test_both_v1`, 200 starts), final checkpoints:

| Model | Success | Wilson 95% CI |
|---|---:|---|
| Both-random PPO from imitation, s0 | 0/200 (0%) | 0–1.9% |
| Both-random PPO from imitation, **s1** | **198/200 (99.0%)** | 96.4–99.7% |
| Both-random PPO from imitation, s2 | 11/200 (5.5%) | 3.1–9.6% |
| Wide fixed-target models, s0 / s1 / s2 (zero-shot) | 0 / 0 / 0 of 200 | |

By the pre-declared reading (at least 2 of 3 seeds ≥ 80%) this is **not yet a success**. One seed shows the method can solve the task to the expert's level (99%). The wide fixed-target models fail completely when the target moves, as expected: they never saw it move, and their input scaling treats target position as a constant.

### 24.2 Diagnosis: an early collapse that every run then has to recover from

Development-set curves (50 starts, every 50k):

| Run | Imitation start | First evaluations | First ≥ 50% |
|---|---|---|---|
| ±4 cm, s0/s1/s2 | 2 / 12 / 12% | fall to 0% by about 250–300k | 850k / 650k / 600k |
| Wide, s0/s1/s2 | | 0–20%, then 0% | 1,250k / 850k / 700k |
| Both random, s0/s1/s2 | 24 / 32 / 10% | 0–14%, then 0% from 100k | never / 1,950k / never |

**What the collapse looks like:**

- In every run, success falls to about 0% within the first 50–100k interactions after the 20k critic-only warm-up.
- The value network ("critic") is still poor exactly then. Its explained variance at 25–90k is 0.0–0.35 in most runs, against about 0.9 later. Early actor updates therefore follow noisy advantage estimates.
- The imitation loss does not prevent the collapse: its average error stays tiny (about 0.005–0.015). The skills that break, placement and release, are a small fraction of the demonstration steps.

**After the collapse:**

- The policies settle in a "grasp, lift and hold" optimum, with mean maximum stage about 2 and episode return about −130. PPO must then rediscover placing and releasing.
- That took 0.6–0.85M interactions at ±4 cm, 0.7–1.25M at the wide range, and 1.95M to more than 3M here.
- Both-random seeds 0 and 2 were still in this phase when training stopped. From about 2M they carried the cube onto the target (stage-3 fraction rising to 20% and 38% of steps, mean maximum stage about 2.9) but did not yet release it stably.

**Literature:** PIRLNav (Ramrakhya et al., CVPR 2023) reports the same catastrophic early collapse when an imitation-pretrained actor is fine-tuned with actor-critic RL before the critic is trained. Their remedy is a critic-only phase that then hands over gradually to actor updates.

## 25. Declared follow-up: is it just slow, and does a gradual hand-over prevent the collapse?

Two independent questions, submitted together by `run-both-fixes.sh`:

**A. Continuation (just slow?)**

- Seeds 0 and 2 of job 62745595 continue for **2,048,000** more interactions with `train_ppo_from_bc.py --continue-from` and `continue-ppo-from-bc.slurm`.
- The weights, noise level, optimizer state and frozen normalizer are all carried over. No imitation loss (it had decayed to below 10⁻⁶) and no warm-up.
- Before training, each continuation must reproduce its source run's final development-set evaluation exactly, or it stops.

**B. Gradual hand-over (prevents the collapse?)**

- New runs from the same imitation students (job 62745594, seeds 0/1/2), 3,072,000 interactions (`train-ppo-from-bc-gradual.slurm`).
- **The one change:** the critic-only phase is lengthened from 10 to **100 rollouts** (204,800 interactions), after which the actor learning rate **ramps linearly from 0 to full over 100 rollouts**.
- The ramp uses separate actor and critic parameter groups, because Adam would undo a loss-scaling ramp.
- Everything else is unchanged. The imitation-loss decay still starts when the critic-only phase ends.
- Local check: during the critic-only phase KL ≈ 0 and the actor scale is 0; the scale then reaches 1/3, 2/3 and 1, as designed.

**Fresh test:** `stack_test_both_v2.json`, 200 starts, seed 20261196, never used. The first both-random test set (v1) has now been used and is not reused for this decision. All eight final policies are scored on it with paired comparisons (`evaluate-both-v2.slurm`): original s0/s1/s2, gradual s0/s1/s2 and continued s0/s2.

**Pre-declared reading:**

- **A:** if continued seeds 0 and 2 both reach ≥ 80%, the original recipe was just slow at this task size.
- **B** counts as better if at least 2 of 3 gradual seeds reach ≥ 80% on v2, and their development success does not fall to 0% for more than two consecutive evaluations after the hand-over.

Either outcome is reported. A and B are not combined.

### 25.1 Status check (2026-11-25): execution not yet established

The project owner checked VSC on 2026-11-25 and verified that `run-both-fixes.sh`,
`continue-ppo-from-bc.slurm`, `train-ppo-from-bc-gradual.slurm`,
`evaluate-both-v2.slurm`, and `project-files/evaluation/stack_test_both_v2.json` exist.
No matching continuation, gradual-handover, or v2 final-test logs were found in the
result directories searched, and the expected `both-pipeline-jobs.txt` manifest was
absent. SLURM accounting verification remains pending. These missing files are an
incomplete search observation; they do not establish that jobs were never submitted or
did not run. No job IDs, outcomes, or test-set use are inferred here.

The checked-in launchers specify the following planned work:

- **Continuation A:** array seeds 0 and 2 from PPO source job 62745595, 2,048,000
  additional timesteps per seed, 4 CPUs, one node/task, `batch` on `wice`, account
  `lp_deeplearning_gt_2026b`, 3-hour limit. Requires each source log and run directory,
  including `final_model.zip`, `vecnormalize.pkl`, `config.yaml`, `eval_set.json`,
  `eval_log.csv`, and `metadata.json`. It writes continuation runs and
  `ppo-continue-JOB_SEED.out/.err`; the exact source final development evaluation must
  reproduce before continuation.
- **Gradual hand-over B:** seeds 0–2 from BC job 62745594, 3,072,000 timesteps each,
  4 CPUs, one node/task, same partition/account, 3-hour limit. It uses the both-random
  config, initial standard deviation 0.3, 100 critic-only rollouts, 100-rollout actor
  learning-rate ramp, imitation coefficient 1.0 with 0.99 decay and batch 256. Requires
  each BC source run and its final model, normalizer, config, evaluation set/result, and
  metadata. Expected outputs include `ppo-gradual-JOB_SEED.out/.err`, a run directory,
  model/normalizer, config, metadata, summary, evaluation log, and progress data.
- **Paired test:** after both training branches succeed, evaluate original seeds 0/1/2,
  gradual seeds 0/1/2, and continued seeds 0/2 (eight final policies) on the same v2
  200-pose set. 1 CPU, one task, same partition/account, 2-hour limit. Expected outputs
  are `final-test-both2-JOB.out/.err` and `results/final-test-both-v2-JOB/` with per-run
  results and summary. The pipeline requests this test with `afterok` on the gradual and
  continuation array jobs.

The v2 JSON metadata records seed 20261196, 200 poses, movable jitter X ±0.05/Y ±0.10 m,
target jitter X ±0.04/Y ±0.10 m and minimum separation 0.10 m; its `pose_format` is
nine values including target X/Y. Its prose `description` incorrectly says the target
is fixed and poses contain only seven values. The generator metadata and pose format
indicate both-cube variation, but this discrepancy must be resolved against the actual
pose records and evaluator behavior before use. Its prior use must also be checked through
SLURM accounting and available VSC archives/logs; do not run the final evaluator or
regenerate/overwrite the set until that check is complete.

**Approval gate:** the VSC job approval request is recorded in
`docs/vsc-job-approval-request-2026-11-25.md`. It is conditional on first checking SLURM
accounting and all accessible project/result locations for prior submissions, outputs,
and any use of the reserved v2 set. Missing logs alone do not satisfy this gate. No
submission or v2 evaluation is authorized by this status entry.

## 26. vsc39425 access and reproducible fresh-start plan (2026-11-25)

The project owner reports that the original VSC checkpoints are under account `vsc39402`
and the active account is `vsc39425`. The requested search of current-account VSC storage
could not be performed from the local workspace: it has no VSC filesystem mount or
cluster connector, and the desktop computer-use bridge was unavailable. The tracked local
archive `results/ppo-from-bc-both-62745595/` contains metadata, summaries and evaluation
logs, but no model `.zip` or `vecnormalize.pkl` checkpoint files. This does not establish
whether vsc39425 can access a copy elsewhere.

Prepared a new, reproducible fallback described in
`docs/vsc39425-both-random-workflow-approval-2026-11-25.md`, with scripts/config
`run-both-vsc39425.sh`, `collect-demonstrations-both-vsc39425.slurm`,
`evaluate-final-both-vsc39425.slurm`, `project-files/configs/bc_stack_both_vsc39425.yaml`.
It is a fresh demonstrations → BC → PPO-from-imitation workflow, not a continuation. It
keeps the established both-random environment, 600 demos, BC fitting protocol, three
seeds, 3,072,000-step PPO budget, and uses the 100-rollout critic warm-up plus 100-rollout
actor LR ramp. The historical 99% seed-1 v1 result remains descriptive context only; the
new evaluation is a separate three-seed result on fresh poses.

Seed assignments reserved: 20261197 for a 50-pose development set, 20261198 for 600
demonstrations, and 20261199 for a 200-pose final test. The test is not the reserved
`stack_test_both_v2` set. Generate the sets on VSC and save/commit them before submitting.
The eval-set generator description was corrected so randomized target poses are described
as nine-value poses with both cubes varying. Per the owner's instruction, no jobs have
been submitted; first search current-account storage and confirm persistent `$VSC_DATA`
quota, then obtain approval before running the pipeline.

## 27. Preliminary record: fresh both-random run with gradual actor handover (2026-11-26)

The owner pulled the newly pushed outputs before analysis. The fresh workflow used
development set seed 20261197 (50 poses), demonstration seed 20261198 (600 episodes),
and locked test seed 20261199 (200 poses). The test is separate from and does not use
`stack_test_both_v2`.

### Jobs and data

| Step | Job | Result |
|---|---:|---|
| Expert demonstrations | 62884076 | 590/600 usable (98.3%), 69,842 transitions |
| BC array, seeds 0/1/2 | 62884077 | completed; all three final models and development evaluations recorded |
| Gradual PPO array, seeds 0/1/2 | 62884078 | completed; 3,072,000 steps per seed; all `.err` files empty |
| First final-test attempt | 62884079 | failed while loading PPO optimizer state (different parameter-group count) |
| Final-test rerun | 62901344 | completed for all three seeds on the same 200-pose test |

The successful rerun loads the saved policy weights for inference without restoring the
training optimizer. Its archive records test-set SHA-256
`456755e41f874bebeab63109c5ef8b9ec92600e20bbad7f2f7b7b607e92e35a7`. The failed test
attempt produced no test result; use job 62901344's archived outputs below. Checkpoints
were not modified during this analysis.

### BC start points

The three BC policies reproduced exactly when PPO initialized (`REPRODUCED=True`). Their
development-set success was 28/50 (56%), 9/50 (18%), and 8/50 (16%) for seeds 0/1/2.
Held-out episode action MSE at epoch 40 was 0.00346, 0.00327, and 0.00308 respectively.
The fresh demonstrations had a similar usable count to the prior both-random corpus
(590/600 versus 594/600), but the BC seed ranking differed from the earlier 24/32/10%
development results: seed 0 started stronger while seeds 1 and 2 started weaker.

### Learning curves and critic

The gradual schedule used 100 critic-only rollouts (204,800 steps), followed by a linear
100-rollout actor learning-rate ramp to full rate (about 409,600 steps total before full
actor rate). The 49k development evaluations reproduced the BC rates. By approximately
250k, success had fallen to 0%, 0%, and 6% for seeds 0/1/2. At that point the recorded
explained variance was already about 0.90, 0.86, and 0.93; near 400k it was about 0.92,
0.94, and 0.99. Thus the longer warm-up improved the critic before full actor rate, but
the early success collapse still occurred while critic explained variance was high.

| Seed | First >=50% development success | First >=80% | Final development success | Final mean max stage / return | Longest run of zero-success evaluations after 204.8k |
|---|---:|---:|---:|---:|---:|
| 0 | 1.50M | 1.65M | 100% | 4.00 / -26.2 | 15 |
| 1 | 2.90M | 2.95M | 84% | 3.62 / -71.4 | 52 |
| 2 | Not reached | Not reached | 0% | 2.86 / -109 | 38 |

Success was evaluated on the 50-pose development set approximately every 50k steps. Seed
0 recovered first and finished strongly. Seed 1 remained at zero for most of training and
recovered only near the budget limit. Seed 2 had intermittent low success but never
reached 50%, and ended in a grasp/lift/align-without-release regime. Explained variance
was generally high after the ramp period (roughly 0.8-1.0 at the final evaluations), so
the failed seed's poor task success did not coincide with a persistently unfit value
function.

The predeclared development stability condition (no more than two consecutive zero-success
evaluations after handover) was not met by any seed. Even counting only after the actor
learning-rate ramp reached full rate, the longest zero runs were 11, 48, and 38 evaluations.
This does not support the claim that gradual handover prevents collapse. It is consistent
with a benefit from improved critic preparation followed by recovery in two seeds, but
does not establish that the schedule caused the recovery.

### Locked final test and comparison

| Fresh gradual PPO seed | Final test successes / 200 | Rate | Wilson 95% interval |
|---|---:|---:|---|
| 0 | 196/200 | 98.0% | 95.0-99.2% |
| 1 | 165/200 | 82.5% | 76.6-87.1% |
| 2 | 0/200 | 0% | 0-1.9% |

Two of three seeds met the fresh-test threshold of 80%, so the final-test component of
the predeclared criterion was met. The development stability component failed, so the
combined criterion was not met. Across the three seeds the descriptive total was 361/600
(60.2%); the strong seed variation makes that pooled number an incomplete summary.

The previous both-random PPO-from-imitation test (job 62745596) scored 0%, 99%, and 5.5%.
The new test therefore has two seeds above 80%, versus one previously, while one new seed
still scored 0%. These are separate training corpora and separate test sets, not a paired
comparison. Treat the change as suggestive evidence about this fresh run, not a causal
estimate of the actor learning-rate ramp. The new held-out results are now available, but
one 200-pose test set does not establish generalisation beyond its stated distribution.

**Preliminary interpretation:** the ramped schedule did not eliminate collapse or seed
sensitivity. It allowed seeds 0 and 1 to recover by the end and score well on the fresh
test; seed 2 did not recover. The high explained variance during extended zero-success
periods suggests that critic weakness alone is not a sufficient explanation for the
failure mode. Preserve these outcomes, including the unsuccessful seed, as recorded.

Source records: `demos-both-new-62884076.out`, `stack-bc-62884077_{0,1,2}.out`,
`ppo-gradual-62884078_{0,1,2}.out`, `test-both-new-62884079.err`,
`test-both-new-62901344.out`, and
`results/final-test-both-vsc39425-62901344/summary.json` plus its three per-seed JSONs.
No follow-up experiment is declared in this section.

## 28. Predeclared next step: continue fresh seed 2

The preliminary analysis leaves a narrow question: the fresh seed-2 policy ended at
0% on development and final test, but its mean maximum stage was 2.86, while the critic
explained variance was high. Test whether additional optimization from that exact final
checkpoint recovers stacking.

**Single change:** continue seed 2 from the final checkpoint of gradual PPO job 62884078
for 2,048,000 additional interactions, with no BC loss or new warm-up. Preserve the
original final model, normalizer, logs, and test archive; continuation must write a new
run directory and reproduce the source's final development success count before training.
Use the existing continuation implementation so the optimizer state and frozen
normalizer are carried forward.

**Locked evaluation:** before submitting training, generate and commit
`stack_test_both_vsc39425_continue_s2_v1.json` with seed 20261200, 200 poses, movable
jitter X +/-0.05/Y +/-0.10 m, target jitter X +/-0.04/Y +/-0.10 m, zero yaw, and at least
0.10 m separation. Evaluate the preserved seed-2 baseline and the continued final
checkpoint once on these same poses. Do not use either existing both-random test set.

Generate it from the project root after pulling `improving` on VSC:

```bash
python project-files/scripts/make_eval_set.py \
  --name stack_test_both_vsc39425_continue_s2_v1 --seed 20261200 --n 200 \
  --jitter-x 0.05 --jitter-y 0.10 --yaw 0 \
  --target-jitter-x 0.04 --target-jitter-y 0.10 --min-separation 0.10
```

**Decision rule:** continuation supports the "additional time is sufficient for this
seed" hypothesis only if the continued checkpoint reaches at least 80% on the fresh test
and at least 80% on the existing development set. Report paired McNemar and Wilson
intervals against the preserved baseline on the fresh poses. This is one-seed evidence;
it does not change the three-seed result or establish generalisation beyond the tested
distribution.

Prepared launchers: `continue-vsc39425-seed2.slurm`,
`evaluate-vsc39425-seed2-continuation.slurm`, and
`run-vsc39425-seed2-continuation.sh`. The pipeline refuses to submit unless the fresh
test-set file and required source artifacts exist. It has not been submitted. Generate
and commit the dataset first, then run the pipeline on VSC under vsc39425.
