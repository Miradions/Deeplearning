# Local feasibility validation

These are scripted-expert results, not learned-policy results. No VSC job ran.
Protocol: `docs/three-cube-diagnostic.md`; fixed seed 20261217, 30 contexts.

- Two cubes: 29/30 successes.
- Three cubes: 26/30 complete towers, all stable through 50 withdrawal steps.
- Four new environment/continuation regressions pass.
- Full suite: 68 tests, 67 pass, one pre-existing OOD fixture error (one-step
  episodes cannot pass its required expert feasibility gate).
- New SLURM script passes Git Bash syntax validation.
- Selected trained ramp400 seed1 artifacts are absent locally. The evaluator
  rejects missing artifacts rather than substituting a smoke model.

The run metadata records the actual pre-commit working-tree state. Source changes,
fixed contexts and these results are archived together in the subsequent commit.
