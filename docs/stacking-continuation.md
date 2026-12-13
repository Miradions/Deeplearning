# Longer original-reward training while hardware testing is queued

Submit `sbatch continue-stacking.slurm` from the VSC project root. Two array tasks
resume the final original-reward controls of entropy comparison 62735412:
index 0 resumes source index 0 (seed 0, final validation 72%); index 1 resumes
source index 2 (seed 2, final validation 92%). These sources were chosen using
the existing training-validation record, not the reserved 200-pose comparison.

Each requests four CPU cores and two hours and adds 2,048,000 transitions. Source
run counters were 1,024,000, so the resumed model counter should reach 3,072,000;
ancestor curriculum interactions are still additional. Matching optimizer state,
normalization and seed are restored. Physics states/partial rollouts are not restored,
so continuation is not bitwise identical to an uninterrupted run. Source artifacts
are not overwritten; new run directories record provenance.

Keep original reward (flatness weight default zero), entropy .01, movement limit
.01 m, target KL .02, four workers, 512 steps per worker, fixed easy ready pose,
XY ±4 cm, zero yaw, 300-step horizon and original 50-pose validation. Only the
additional budget and experiment name change. No 16-worker setting or new reward
is bundled into this run. The trainer validates resume compatibility.

This is further training of selected successful sources, not another controlled
hyperparameter test, not evidence that time alone fixes learning, and not a full
three-seed rerun. Preserve seed 1's earlier failure and negative comparisons.
The reserved 200-pose set is excluded from callbacks; having already been inspected,
it cannot support a new untouched-test claim for this continuation.

The pending GPU benchmark can remain queued independently; CPU training may also
queue under account/resource limits. Neither GPU priority nor completion is
guaranteed. No GPU is requested by this launcher. Inspect validation history and
failure types after completion rather than automatically increasing the range.
