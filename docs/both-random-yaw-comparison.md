# Matched both-random yaw comparison

## Question

Does training with movable-cube yaw randomized over +/-45 degrees improve stacking on a held-out task where both cube positions and movable yaw vary, relative to the same BC-to-PPO-from-imitation recipe trained with zero yaw?

This is the next spatial-randomization experiment after the predeclared single-seed continuation. It is a **matched-budget two-arm comparison**. It must not be combined with or presented as an equal-budget result from the earlier three-seed 3.072M run, or as a multi-seed replication of the seed-2 continuation.

## Fixed environment and method

Both arms keep the existing both-cube position ranges (movable X +/-5 cm, Y +/-10 cm; target X +/-4 cm, Y +/-10 cm; minimum separation 10 cm), EE action mode, 300-step episodes, shaped reward, and `carry_flatness_weight: 0`. The sole environment factor between arms is movable-cube yaw:

- **Yaw arm:** uniform yaw in [-0.785398..., +0.785398...] radians.
- **Matched control:** yaw fixed at zero.

Both arms use 600 expert episodes (dataset seeds 20261202 yaw / 20261205 control), failed episodes retained in metadata and excluded from BC fitting, three BC seeds 0/1/2 (40 epochs, batch 256, Adam lr 1e-3), then PPO from imitation with the same 100 critic-only rollouts and 100-rollout actor learning-rate ramp. PPO budget is **5,120,000 environment steps per seed including warm-up** in both arms. The config files must remain identical except for the name and `spawn_yaw_jitter`.

## Fresh datasets and expert gates

Run `bash prepare-both-yaw-eval-sets.sh` on VSC after pulling `improving`. It generates four sets through the repository generator and validates them with `validate_yaw_eval_sets.py`:

| Role | Seed | Poses | Distribution |
|---|---:|---:|---|
| yaw expert validation | 20261201 | 100 | Both positions randomized, movable yaw +/-45 degrees |
| yaw development | 20261203 | 50 | Same combined distribution; used for monitoring only |
| locked final test | 20261204 | 200 | Same combined distribution; shared by both arms, once only |
| zero-yaw expert validation | 20261206 | 100 | Same position randomization, yaw fixed at zero |

Each set has a unique generator seed. The validator checks exact ranges, pose count/format, minimum separation, within-set uniqueness, cross-set disjointness and yaw limits. Commit and push all four generated JSON files on `improving` **before training or test use**. The data-collection job excludes the development set via its config and additionally excludes both expert-validation sets and the locked test set. Demonstration seeds are distinct from evaluation seeds.

Each scripted-expert validation job must achieve at least **95/100 successful, placed episodes**. Each 600-episode demonstration collection must yield at least 570 usable episodes under the collector gate. If either expert gate fails, stop the pipeline before collecting or training that arm; diagnose the expert separately.

## Predeclared decisions

1. **Training/evaluation viability:** each arm must have at least two of its three final development scores >=80% (40/50) and at least two of three final-test scores >=80% (160/200). The yaw arm's threshold is the primary task criterion.
2. **Collapse stability:** for each arm, at least two of three seeds must not have more than two consecutive zero-success development evaluations after the 100-rollout actor ramp ends. Development evaluations occur every 50,000 environment steps. Report each run's full curve and failures, including seeds that collapse.
3. **Spatial-randomization comparison:** evaluate all six final checkpoints on the same locked 200 poses. Report per-seed paired rates and exact McNemar tests for yaw-trained versus zero-yaw controls at each matching seed, plus the pooled paired comparison. Attribute a consistent improvement to yaw training only if all three paired differences favor the yaw arm and the pooled exact McNemar p-value is <0.05. Otherwise report the outcome without claiming a causal gain.
4. Use final checkpoints only, frozen normalizers, Wilson 95% intervals, and the committed test-set hash. The test is not for model selection and may be used only once.

## Run sequence

After the four set files are committed and pushed:

```bash
git pull --ff-only origin improving
bash run-both-yaw-comparison.sh
```

The pipeline validates the committed datasets and submits expert validation, demonstrations, BC, the two 3-seed PPO arrays, and one paired six-policy final test with `afterok` dependencies. It records all actual job IDs in `both-yaw-comparison-jobs.txt`. It does not submit if any dataset is missing from Git or the branch is not `improving`. The final job also writes `yaw_comparison_summary.json` with per-seed paired outcomes, pooled McNemar, final development rates, and post-ramp collapse-stability counts.

For review from a checkout with the project environment:

```bash
.venv-aloha/Scripts/python.exe project-files/tests/test_yaw_experiment_plan.py
.venv-aloha/Scripts/python.exe project-files/tests/test_final_test_reporting.py
bash -n prepare-both-yaw-eval-sets.sh run-both-yaw-comparison.sh
```

## Keep reward work separate

Do not change the reward, penalties, actor/critic schedule, model size, or curriculum in this comparison. A later, separately budgeted experiment may restructure reward terms to improve sample efficiency and prevent policy collapse. It needs its own preregistered question and matched controls.

## Interpreting the prior continuation

The previously equal-budget three-seed gradual PPO comparison trained each seed for 3.072M steps and scored 98%, 82.5%, and 0% on its 200-pose test. The predeclared continuation trained only failed seed 2 for an additional 2.048M steps (5.12M total): its final development rate was 48/50 (96%), and its paired held-out test rate was 175/200 (87.5%), versus 1/200 for the preserved baseline on those same poses. This is evidence of recovery for one extended-training seed, not an equal-budget comparison or a three-seed estimate. The new two-arm experiment therefore gives both yaw and zero-yaw controls the same 5.12M budget and independently collected demonstrations.
