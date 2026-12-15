# Can the existing policy build a three-cube tower?

Preregistered diagnostic, 15 December 2026. Evaluation only; no training or tuning.
The actor is fixed in advance: final actor-ramp-400 seed 1, the existing fallback.
Its model and frozen normalizer must match the archived SHA-256 values in
`results/actor-lr-ramp400-provenance-evaluation-63025330.json`. Local smoke models
must not be substituted. Recorded VSC paths are tried first, then the same run
basename under the current project's `runs/`; either location must match hashes.

Thirty new contexts use seed **20261217**, with the existing both-position-random,
yaw-randomized training ranges. Both movable cubes and the base are >=10 cm apart
initially. The committed nine-value first pose and seven-value third pose fully
specify each scene. These are diagnostic contexts, not a new claim of robust
three-seed generalization. Once evaluated they are exposed.

For each context, compare the ordinary two-cube task against a three-cube scene:

- The blue base stays static, matching the original environment. Red and green
  cubes are both dynamic and present from the start, using identical mass,
  inertia, friction and contact parameters. No extra block is spawned mid-run.
- The same frozen actor first stacks red on blue, then green on red. A simple
  sequencer changes which pair populates the 51-value observation only after
  the first placement passes the existing success detector. It never resets
  physics, the arm or block poses. Each placement has the original 300-step cap.
- The second placement targets the actual dynamic red cube, including its
  height, rather than a fixed elevated pedestal. A fallen/displaced middle cube
  invalidates full-tower success. Both links must meet the existing alignment,
  tilt and speed tolerances, support contact and robot clearance, with the
  gripper open, for ten consecutive steps.
- After success, a fixed open-gripper withdrawal command runs for another
  50 steps (one second). Full-tower success requires both links to stay stable
  throughout this verification. This withdrawal and pair selection are explicit
  controller assistance, not newly learned skills.

The third cube is absent from the policy's observation until selected, although
it can collide with the robot throughout. The elevated target's Z coordinate is
outside the training distribution; the original frozen normalizer may clip it.
Initial raw and normalized target inputs are saved for both placements. No input
statistics or coordinates are patched to make the experiment work.

Report baseline successes /30, first-placement successes /30, second-placement
success conditional on reaching it, full towers /30, Wilson 95% intervals, failure
predicates and extra-verification survival. A single verified full tower answers
whether this assisted reuse *can* work on these contexts; >=24/30 is the declared
80% diagnostic threshold. Neither result establishes autonomous block selection,
a movable base, five-cube stacking or reliability across training seeds. Do not
change this threshold or select another policy after viewing outcomes.

The scripted expert runs the same scenes as a separate feasibility control. Its
results and generated-model engineering tests cannot establish learned-policy
performance. Expert failures remain in the report; no contexts are filtered.

## Execution

**Owner update, 15 December 2026:** VSC is no longer available. Prefer the local
Windows launcher below. This machine has 16 logical CPU cores and an RTX 4060
Laptop GPU; the current torch installation is CPU-only. MuJoCo simulation and
small-policy inference can run on CPU without installing GPU packages.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run-three-cubes-local.ps1
# If the original run was saved elsewhere:
powershell -NoProfile -ExecutionPolicy Bypass -File .\run-three-cubes-local.ps1 -RunDir 'C:\path\to\saved-run'
```

The saved run must contain the original `final_model.zip`, `vecnormalize.pkl`
and `config.yaml`. The launcher verifies recorded model/normalizer hashes and
config, runs relevant regressions, and performs the paired local policy test.
Without these artifacts it fails before creating a result directory. It does
not retrain or substitute an untrained smoke model. The searched local project,
usual download/document/desktop/OneDrive folders and downloaded project ZIPs did
not yield the research model. Git history, releases and Actions artifacts did
not provide it either. Recovering a saved copy or separately authorizing a new
training run is required; new training would answer a different question.
The execution-policy option applies only to this PowerShell process; it does not
change the machine's persistent script policy. The local launcher was executed
and correctly stopped at the missing-checkpoint gate before creating outputs.

The VSC job below is retained as an alternative for anyone with cluster access.

Local simulator/regression checks can run without the trained VSC artifacts.
The actual policy test requires the model and normalizer on VSC. The assistant
does not access VSC or submit jobs, as required by AGENTS.md. On VSC, from the
project directory, the owner runs:

```bash
git pull --ff-only origin lito
sbatch --export=ALL evaluate-three-cubes.slurm
```

The CPU job loads the verified modules/runtime, runs the relevant three-cube and
inference regressions, validates checkpoint hashes, evaluates expert and policy,
and writes `results/three-cube-diagnostic-JOB/{expert,policy}/` with per-episode
JSON, summaries, metadata, input hashes and Git commit. It never updates weights
or normalizers. It deliberately does not invoke the unrelated, currently broken
OOD integration fixture. A failed runtime/provenance/test gate exits nonzero.

No learned-policy result is available until that job completes. Preserve and
archive unsuccessful outcomes alongside successful ones.

## Local engineering and expert results (15 December 2026)

The scripted expert completed 29/30 ordinary two-cube episodes and 26/30 full
three-cube towers, with all 26 surviving the entire one-second withdrawal check.
First placement passed in 29/30 three-cube scenes; second placement passed in
26/29 reached scenes. One first-placement failure ended at 9.14 degrees tilt;
the three second-placement failures ended at 5.35, 5.26 and 5.38 degrees, exceeding
the unchanged 5-degree threshold. All four failures timed out. No scenes were
removed. Archive: `results/three-cube-expert-local-20261215/`.

Four new regressions pass. The complete local suite runs 68 tests: 67 pass and
the previously identified OOD one-step expert-feasibility fixture still errors.
Git Bash validates the new SLURM syntax. The selected trained model is absent
locally; learned-policy evaluation has not run, and no VSC job was submitted.
