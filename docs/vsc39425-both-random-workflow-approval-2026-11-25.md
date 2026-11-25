# VSC vsc39425: both-cubes-randomized fresh-run workflow

**Approval status: prepared, not submitted.** The local workspace has no mounted VSC
filesystem or VSC connector. The local SSH configuration is inaccessible to this process,
so no search of `$VSC_DATA`, `$VSC_SCRATCH`, home, or other vsc39425 storage was possible.
The tracked historical archive `results/ppo-from-bc-both-62745595/` contains summaries,
metadata and evaluation logs but no `.zip` or `.pkl` checkpoint files. That does not prove
the original checkpoints are unavailable on VSC. Run the current-account search below
first; if the original seed-1 model and normalizer are found, verify their provenance and
decide whether to use them before starting a scratch pipeline.

The new pipeline is explicitly a **fresh train from expert demonstrations and BC**. It
does not continue the historical seed-1 model. The reported 99% seed-1 result on
`stack_test_both_v1` is historical context only. Since its checkpoint is not in the local
archive, the new final-test comparison will include only the three new seeds; do not imply
a paired comparison with the historical score.

## 1. Search current-account VSC storage first

In a VSC terminal logged in as `vsc39425`, from any directory:

```bash
id
printf 'VSC_DATA=%s\nVSC_SCRATCH=%s\nHOME=%s\n' "$VSC_DATA" "$VSC_SCRATCH" "$HOME"
for root in "$VSC_DATA" "$VSC_SCRATCH" "$HOME"; do
  [ -d "$root" ] || continue
  find "$root" -type f \( \
    -name 'final_model.zip' -o -name 'vecnormalize.pkl' -o \
    -name '*62745595*' -o -name '*both*seed1*' \
  \) -print 2>/dev/null
done
```

For every plausible run, record the resolved path, file sizes/timestamps, and hashes; read
`metadata.json`, `config.yaml`, `summary.json` and `eval_log.csv`. Confirm the model belongs
to both-random seed 1 (historical PPO job 62745595), has the matching frozen normalizer,
and is readable under the current account. Search all roots that actually exist and that
vsc39425 can read. If found, do not overwrite or describe a fresh run as a continuation;
the prepared pipeline below remains a separate scratch alternative.

If the original checkpoint is not found after that search, verify the current account's
persistent project location and available space before training:

```bash
cd "$VSC_DATA/deep_learning/project"
pwd
df -h "$VSC_DATA"
quota -s 2>/dev/null || true
```

The job scripts write models and normalizers to `runs/` relative to the submitted project
root. Use this location only after confirming it is persistent and has enough quota.

## 2. Predeclare new datasets and seed assignments

The next free seeds from the project registry are assigned as follows:

| Purpose | Seed | Size |
|---|---:|---:|
| New development set | 20261197 | 50 |
| New expert demonstrations | 20261198 | 600 |
| New final test set | 20261199 | 200 |

Do not use reserved `stack_test_both_v2.json` (seed 20261196). Generate and retain the
new datasets before submission; commit their JSON metadata/poses to the working branch
before any training starts. In a VSC terminal, from the project root:

```bash
module load PyTorch-bundle/2.1.2-foss-2023a-CUDA-12.1.1
module load Mesa/23.1.4-GCCcore-12.3.0
source .venv-aloha/bin/activate
python project-files/scripts/make_eval_set.py --name stack_dev_both_vsc39425_v1 \
  --seed 20261197 --n 50 --jitter-x 0.05 --jitter-y 0.10 --yaw 0 \
  --target-jitter-x 0.04 --target-jitter-y 0.10 --min-separation 0.10
python project-files/scripts/make_eval_set.py --name stack_test_both_vsc39425_v1 \
  --seed 20261199 --n 200 --jitter-x 0.05 --jitter-y 0.10 --yaw 0 \
  --target-jitter-x 0.04 --target-jitter-y 0.10 --min-separation 0.10
```

The demonstration collector uses the new development set path and excludes development
starts (including target positions) from collection. The test uses a separate seed and
is not the reserved v2 test. Check the JSON metadata says both cubes vary and each pose
has nine values. Evaluate the final test once, after training, on final checkpoints only.

## 3. Workflow and SLURM resources

The prepared `run-both-vsc39425.sh` submits an `afterok` chain:

| Job | Script | Array | Resources per task | Work |
|---|---|---|---|---|
| Expert data | `collect-demonstrations-both-vsc39425.slurm` | none | 1 CPU, 30 min | 600 scripted episodes, config `bc_stack_both_vsc39425.yaml`, demo seed 20261198, ≥95% usable gate |
| BC | `train-bc-wide.slurm` | 0–2 | 1 CPU, 30 min | Three independent students, 40 epochs, batch 256, Adam 0.001; drops failed episodes during fitting |
| PPO from imitation | `train-ppo-from-bc-gradual.slurm` | 0–2 | 4 CPUs, 3 h | 3,072,000 steps per seed; BC initialization, 100 critic-only rollouts, 100-rollout actor LR ramp, std 0.3, imitation coefficient 1.0/decay 0.99/batch 256 |
| Locked final test | `evaluate-final-both-vsc39425.slurm` | none | 1 CPU, 2 h | Three new final checkpoints on the same new 200-start test; archive under `results/` |

All jobs request cluster `wice`, partition `batch`, account
`lp_deeplearning_gt_2026b`, load the documented PyTorch/Mesa modules, activate
`.venv-aloha`, use OSMesa and set BLAS/OpenMP threads to one. They write checkpoints and
normalizers under `$VSC_DATA/deep_learning/project/runs/` when submitted from that project
root. If the scheduler site rejects a requested walltime, stop and seek revised approval;
do not alter resources ad hoc.

After the original-checkpoint search, seed-set generation, persistent-storage check and
approval, the exact submission command is:

```bash
cd "$VSC_DATA/deep_learning/project"
bash run-both-vsc39425.sh
```

The command emits and appends `COLLECT`, `BC`, `PPO_GRADUAL` and `TEST` job IDs to
`both-vsc39425-jobs.txt`. Do not run it before approval. The prepared pipeline has not
been submitted.

Equivalent explicit submissions (the pipeline script above is preferred because it
captures IDs and wires the dependencies) are:

```bash
COLLECT=$(sbatch --parsable collect-demonstrations-both-vsc39425.slurm | cut -d';' -f1)
BC=$(sbatch --parsable --dependency=afterok:"$COLLECT" train-bc-wide.slurm \
  "runs/demonstrations/stackboth-vsc39425-${COLLECT}" | cut -d';' -f1)
PPO=$(sbatch --parsable --dependency=afterok:"$BC" train-ppo-from-bc-gradual.slurm \
  "$BC" 3072000 | cut -d';' -f1)
TEST=$(sbatch --parsable --dependency=afterok:"$PPO" evaluate-final-both-vsc39425.slurm \
  "$PPO" | cut -d';' -f1)
```

## 4. Predeclared decision rule

Keep the historical 99% seed-1 result as a descriptive reference. On the new untouched
test, report individual Wilson 95% intervals for each new final seed and paired results
only among policies actually evaluated on the identical new poses. A fresh-protocol
success requires at least two of three new seeds at or above 80%, and development success
must not remain at 0% for more than two consecutive evaluations after hand-over. Preserve
all failures and report deviations. Do not tune based on the locked test.
