# Clean recurrent imitation duration comparison

Declared 15 December 2026 after the first recurrent pilot's development curve
reached 29/40 with clean BC and fell to 0/40 after its first DAgger round.
That pilot's locked test has not informed this design. Preserve its negative
correction result and let its existing bounded recipe finish unchanged.

Question: does longer clean supervised training improve three-cube stacking?
Compare checkpoints after 40 and 80 epochs along exactly one optimizer trajectory.
Use the same original 400 attempted expert scenes (363 successful for fitting),
the same whole-episode supervised split, the same training-only frozen input
moments, model seed 0, GRU128 architecture, losses and Adam lr 0.001. No DAgger,
new demonstrations, learning-rate restart, phase input at deployment, or tuning
on test outcomes. Source corpus SHA-256 must match; failed expert scenes remain
recorded and excluded as in the original fitting procedure.

Fresh development seed 20261225 gives 40 contexts; fresh locked test seed
20261226 gives 100 contexts. Generate and commit both before this run. Check
disjointness against all original expert starts and each other. Monitor every
ten epochs; complete 80 epochs (nominal 60-minute cap, finish current epoch).
Persist both 40- and 80-epoch checkpoints with their normalizers. If the run
cannot reach both snapshots, report incomplete and do not consume the test.

Hash both checkpoints before any test rollouts. Evaluate each once on the same
100 held-out contexts; report full-tower success including the one-second
withdrawal check, stage failures, conditional second-placement scores, Wilson
95% intervals and the exact paired McNemar comparison. >=80/100 for the 80-epoch
checkpoint is the preliminary viability threshold. A supported duration gain
requires positive success difference and exact paired p<0.05. Report the two
criteria separately. Do not select or retrain using the locked results.

This remains a one-seed recurrent-imitation extension, separate from the
historical PPO experiments and the first BC/DAgger pilot. Data, architecture
and controller assistance are unchanged between this comparison's checkpoints;
its sole manipulated factor is additional supervised optimizer epochs.

Implementation: `project-files/scripts/train_three_cube_bc_epochs.py`.
Source corpus: `runs/three-cube-recurrent-pilot-seed0/expert-demonstrations/`.
Models: `runs/three-cube-bc-epochs-seed0/` (ignored).
Small results: `results/three-cube-bc-epochs-seed0/`.
