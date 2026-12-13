# Working locally

You do not need an SSH connection, a VSC account login or compute credits for any
command on this page. Run these in PowerShell from `C:\Deeplearning` using the
existing `.venv-aloha`. Full training experiments remain for VSC later.

## Watch scripted stacking

```powershell
.\.venv-aloha\Scripts\python.exe project-files\scripts\test_scripted_grasp_place.py --viewer --episodes 30 --jitter-x 0.05 --jitter-y 0.10 --yaw 0.785
```

This is the hand-written controller, not a trained PPO policy. It is useful for
checking geometry, gripper motion, randomized starts and the success detector.

## Tests and a tiny training-pipeline check

```powershell
.\.venv-aloha\Scripts\python.exe project-files\scripts\test_stacking_env.py
.\.venv-aloha\Scripts\python.exe -m unittest discover -s project-files/tests -v
.\.venv-aloha\Scripts\python.exe project-files\agents\train_ppo.py --config project-files/configs/smoke.yaml
```

The smoke configuration runs 256 transitions. Its purpose is to verify updates,
checkpoints and logging; it is far too short to demonstrate learned stacking.
Each run prints a new `RUN_DIR`. Do not launch the full-budget configs locally.

## Measure local simulation speed

```powershell
.\.venv-aloha\Scripts\python.exe project-files\scripts\benchmark_env.py --workers 1 2 --steps 100 --warmup 10 --repeats 2 --output runs/local-check/throughput.json
```

The benchmark rejects more workers than available/allocated CPUs. It counts
aggregate environment transitions, excludes startup and rendering, and separately
records worker startup time. Random actions are prepared before timing. It does
not measure PPO training or policy inference. This short local check is not a VSC
performance result. `benchmark.slurm` prepares the 1/4/16-worker study for later;
no job is submitted by creating that file.

## Inspect a saved model and make a video

Use the actual run directory printed by the smoke command, or a downloaded VSC
run directory. Keep `config.yaml`, `metadata.json`, `eval_set.json` and the matching
model/normalization pair together. `--best` selects `best_model.zip` with
`best_vecnormalize.pkl`, falling back to the final pair if no best exists.

```powershell
.\.venv-aloha\Scripts\python.exe project-files\agents\evaluate.py runs/RUN_DIRECTORY --best --output runs/RUN_DIRECTORY/evaluation.json
.\.venv-aloha\Scripts\python.exe project-files\agents\watch_policy.py runs/RUN_DIRECTORY --best --episodes 3
.\.venv-aloha\Scripts\python.exe project-files\agents\watch_policy.py runs/RUN_DIRECTORY --best --episodes 1 --video runs/RUN_DIRECTORY/policy.mp4
```

Playback freezes normalization statistics and uses deterministic actions, just like
evaluation. `--nominal` uses the fixed training pose rather than randomized evaluation
poses. `--speed 0.5` slows the window playback; it does not change simulation dynamics.
The window stays open at the end. A smoke model is explicitly labeled as an
engineering check, and poor behavior at 256 transitions is expected.

## Plot logs and prepare presentation figures

```powershell
# Real experiments only: smoke runs are excluded by default.
.\.venv-aloha\Scripts\python.exe project-files\scripts\plot_results.py --root runs --output runs/results-review

# Inspect engineering smoke logs, with a local benchmark if available:
.\.venv-aloha\Scripts\python.exe project-files\scripts\plot_results.py --root runs --output runs/local-review --include-smoke --benchmark runs/local-check/throughput.json
```

Exports include PNG/SVG figures, a summary CSV and `report.md`. Only matching
experiment configurations and evaluation protocols are aggregated. Repeated runs
of the same seed are not counted as independent seeds. Bands are sample standard
deviations; single-seed runs have no band. Curves only interpolate over shared
measured support. Local and VSC runs stay in separate groups.

The timestep axis excludes prior curriculum stages, so use the total budgets in
the training guide when comparing direct training against curriculum. Do not use
the latest checkpoint from a partially finished experiment as a final conclusion.

After training on VSC, copy entire run directories into `runs/` here and rerun
the same plotting and viewing commands. Until then, the report honestly contains
only local engineering evidence. [presentation-outline.md](presentation-outline.md)
provides a discussion outline with the missing experiment results clearly marked.

Nothing on this page pushes Git changes, connects to VSC or submits SLURM jobs.
