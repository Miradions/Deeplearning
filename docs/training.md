# PPO training and VSC handoff

The simulation and scripted expert are verified locally. The training pipeline has
only been exercised with tiny engineering smoke runs, not a policy-learning
experiment. Run the actual experiments on VSC. No job is submitted by these files.

## Files and experiment definitions

| File | Purpose |
| --- | --- |
| `project-files/agents/train_ppo.py` | PPO, normalization, logging, checkpointing, resume and transfer |
| `project-files/agents/evaluate.py` | Deterministic evaluation with frozen normalization |
| `project-files/configs/smoke.yaml` | 256 transitions, 2 workers, 2 evaluation poses; pipeline check only |
| `project-files/configs/lift_shaped.yaml` | Lift curriculum stage: 512,000 transitions |
| `project-files/configs/lift_sparse.yaml` | Equal-budget sparse-reward lift ablation |
| `project-files/configs/stack_shaped.yaml` | Full stacking: 1,024,000 transitions |
| `project-files/configs/stack_sparse.yaml` | Equal-budget sparse-reward stacking ablation |
| `project-files/configs/stack_randomized.yaml` | Stack with x/y/yaw spawn randomization |
| `project-files/evaluation/eval_set_v1.json` | 20 fixed evaluation poses, generator seed 20261116 |
| `train.slurm` | wICE CPU job; array indices 0/1/2 select seeds 0/1/2 |

All experiments use a 51-value state observation and four actions: XYZ gripper
increments and opening. The environment handles top-down inverse kinematics.
The other arm stays in the model. These are explicit design choices, not a policy
that has learned inverse kinematics. Config files are independent, complete YAML
files; no implicit inheritance is involved.

`train.total_timesteps` counts aggregate transitions across all workers. PPO collects
whole rollouts, so arbitrary budgets can be rounded up by at most one rollout.
The supplied experiment budgets are multiples of the 2,048-transition rollout
(512 steps x 4 environments), so the default budgets finish exactly. The run's
summary records actual transitions, including resumed steps.

## Local setup and short verification

The tested local interpreter is Python 3.11.9; the VSC project previously used
Python 3.11.3. PyTorch 2.1.2 requires NumPy below 2. Core tested package versions
are pinned in `requirements-common.txt`; the Gym-ALOHA Git submodule is pinned
at `6203fac50be47065056b69094e44308972202258`. This is not a complete transitive
Linux lockfile: capture `pip freeze` on VSC after installing and checking it there.

For an existing Windows `.venv-aloha`:

```powershell
.\.venv-aloha\Scripts\python.exe -m pip check
.\.venv-aloha\Scripts\python.exe project-files\scripts\test_stacking_env.py
.\.venv-aloha\Scripts\python.exe project-files\tests\test_training_pipeline.py
.\.venv-aloha\Scripts\python.exe project-files\agents\train_ppo.py --config project-files/configs/smoke.yaml
```

For a fresh standalone Windows setup, from the repository root:

```powershell
git submodule update --init --recursive
py -3.11 -m venv .venv-aloha
.\.venv-aloha\Scripts\python.exe -m pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cpu
.\.venv-aloha\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-aloha\Scripts\python.exe -m pip check
```

No existing run directory is overwritten. If `--run-dir` is omitted, the trainer
creates a unique UTC timestamped directory under `runs/`. Relative paths in configs
and CLI options resolve against the repository root, including when invoked from
another working directory. Only the explicitly supplied config file is loaded.

## Linux environment on wICE

Copy/clone the source and the submodule, not the Windows virtual environment.
Preserve the already working cluster environment if it exists; a fresh setup uses:

```bash
# From the repository root. Load modules BEFORE activating the virtual environment.
module load PyTorch-bundle/2.1.2-foss-2023a-CUDA-12.1.1
module load Mesa/23.1.4-GCCcore-12.3.0
python -c 'import torch; assert torch.__version__.split("+")[0] == "2.1.2"'
git submodule update --init --recursive
python -m venv --system-site-packages .venv-aloha
source .venv-aloha/bin/activate
python -c 'import torch; print(torch.__version__)'
python -m pip install --no-cache-dir -r requirements-vsc.txt
python -m pip check
python -m pip freeze > vsc-environment-freeze.txt
```

The VSC requirements reuse module-provided PyTorch 2.1.2. Verify that import before
installing; do not download a separate CUDA stack. The module names above come
from this project's earlier working VSC setup. If they are unavailable on your
chosen node, inspect `module avail` and adapt the job and environment together;
Linux installation and cluster module availability cannot be verified from Windows.

Keep installation/environment files on persistent storage with sufficient quota.
Use the same module set each time. The original environment's older MuJoCo/dm-control
versions are not assumed to match these new, locally tested pins.

## First allocated cluster check

The account below comes from the project plan; account access and credits still
need verification on VSC. Submit from the repository root so the job can resolve
the source and `.venv-aloha`. The script loads modules, activates the venv, checks
dependencies and then launches exactly one trainer with local workers.

```bash
# Short CPU job, one seed only; does not request a GPU.
sbatch --partition=interactive --array=0 --time=00:10:00 \
  train.slurm project-files/configs/smoke.yaml

# Run the environment checker separately inside an interactive allocation:
srun --clusters=wice --partition=interactive --account=lp_deeplearning_gt_2026b \
  --ntasks=1 --cpus-per-task=4 --time=00:10:00 --pty bash -l
# Inside that allocation: load the two modules above, then activate the Linux venv.
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
python project-files/scripts/test_stacking_env.py
python project-files/scripts/test_scripted_grasp_place.py --episodes 20 \
  --jitter-x 0.05 --jitter-y 0.10 --yaw 0.785
```

The launcher defaults to the `batch` CPU partition and four cores. Short CPU checks
use `interactive`; the documented named debug partitions are GPU partitions.
Do not run simulation/training on a login node. A four-core, two-hour request is a
starting request, not a measured prediction of runtime. Benchmark before long runs.
No explicit memory request is combined with `--cpus-per-task`, following the
site-specific Slurm warning. Inspect your job's memory use before scaling up.

## Training, transfer, and resume

These commands submit real training jobs; they are documentation only until you
explicitly run them. Each default array launches three independent seeds.

```bash
# Stage 1: lift, three seeds.
sbatch train.slurm project-files/configs/lift_shaped.yaml

# Direct full-stack baseline, three seeds.
sbatch train.slurm project-files/configs/stack_shaped.yaml

# Equal-budget sparse-versus-shaped comparison.
sbatch train.slurm project-files/configs/stack_sparse.yaml

# Optional randomized-spawn experiment.
sbatch train.slurm project-files/configs/stack_randomized.yaml
```

For curriculum stage 2, transfer each lift seed's run to the corresponding stack
seed. Use the actual timestamped directory printed as `RUN_DIR=...` by stage 1:

```bash
sbatch --array=0 train.slurm project-files/configs/stack_shaped.yaml \
  --init-from runs/LIFT_SEED_0_RUN_DIRECTORY
# Repeat with --array=1 / --array=2 and their matching lift source directories.
```

`--init-from` copies policy/value weights and normalization statistics from the best
source checkpoint (final if no best exists). It starts a new optimizer, timestep
counter, and output directory under the destination configuration. Action mode,
network architecture and normalization must be compatible. No expert demonstrations
or behavior cloning are injected into PPO.

For an honest direct-versus-curriculum ablation, compare **total** interactions:
512,000 lift + 1,024,000 stack = 1,536,000. Match that total in a direct run:

```bash
sbatch train.slurm project-files/configs/stack_shaped.yaml \
  --set name=stack_direct_matched_budget --set train.total_timesteps=1536000
```

Resume restores optimizer state and the timestep counter. Use the same task,
PPO settings, normalization and seed. `total_timesteps` is an **additional** budget
for resume. A new run directory records its source, leaving the old run intact:

```bash
sbatch --array=0 train.slurm project-files/configs/lift_shaped.yaml \
  --resume runs/LIFT_SEED_0_RUN_DIRECTORY

# Or resume a specific periodic model+normalizer pair from that run:
sbatch --array=0 train.slurm project-files/configs/lift_shaped.yaml \
  --resume runs/LIFT_SEED_0_RUN_DIRECTORY --checkpoint-steps 50000
```

Checkpoint frequency is measured in aggregate transitions, rounded to a vector
step. Environment states and partially collected rollouts are not restored;
resume is not bit-for-bit continuation. SIGINT/SIGTERM save the current pair and
mark the summary interrupted. The SLURM launcher requests a warning 120 seconds
before the time limit; abrupt kills cannot guarantee a final save, so periodic
checkpoints remain important.

## Logs, artifacts, and evaluation

Each run contains:

- `config.yaml`, `metadata.json`, `eval_set.json`: resolved settings, seed, runtime
  versions, Git revision/dirty status, source run and evaluation-data hash.
- `progress.csv` and TensorBoard events: PPO losses, per-term rewards, stage
  occupancy and episode metrics. Raw rewards are preserved by default;
  `VecNormalize` scales observations only.
- `episodes.csv.monitor.csv`: episode returns, lengths, success and maximum stage.
- `eval_log.csv`: fixed-pose success/grasp rates, return, stage and nominal-pose result.
- `best_model.zip` + `best_vecnormalize.pkl`: matching best-evaluation pair.
- `final_model.zip` + `vecnormalize.pkl`: matching final/current pair.
- `checkpoints/ppo_N_steps.zip` + `ppo_vecnormalize_N_steps.pkl`: periodic pairs.
- `summary.json`: completion/interruption status, actual transitions and elapsed time.

Observation statistics are updated only by training environments. Evaluation reads
those statistics without updating them and reports raw environment rewards.
Failed episodes have no steps-to-success value (`null` in JSON, blank in CSV).

```bash
python project-files/agents/evaluate.py runs/RUN_DIRECTORY \
  --best --output runs/RUN_DIRECTORY/evaluation.json
python -m tensorboard.main --logdir runs
```

Standalone evaluation uses all 20 poses by default, even for a smoke run. The smoke
trainer's two-pose checks are only for engineering verification. Training callbacks
also evaluate the nominal pose separately, so fixed-start progress and randomized
generalization are distinguishable.

The fixed set is used for monitoring and checkpoint selection, so it is a held-out
**validation** set, not an untouched final test. For a final generalization claim,
create a separately named, untouched test set. The generator refuses to overwrite
existing sets. Keep all experiment seeds and report variation, not just the best run.

The local benchmark, plot exporter, saved-policy viewer and presentation outline are
documented in [local-workflow.md](local-workflow.md). `benchmark.slurm` prepares the
later 1/4/16-worker VSC measurement without submitting it.

Still pending: measured VSC throughput, full training runs and their learning curves,
mass/friction randomization and final report/poster results.

## References

- [SB3 2.4.1 vectorized environments and VecNormalize](https://stable-baselines3.readthedocs.io/en/v2.4.1/guide/vec_envs.html)
- [wICE quick-start and partition examples](https://docs.vscentrum.be/leuven/wice_quick_start.html)
- [KU Leuven site-specific Slurm guidance](https://docs.vscentrum.be/leuven/slurm_specifics.html)
