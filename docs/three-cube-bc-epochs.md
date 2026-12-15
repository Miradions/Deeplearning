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

## Completed paired result (15 December 2026)

Both checkpoints were saved and hashed before the test. On the same fresh 100
contexts, each requiring both placements and one further second of stable
open-gripper withdrawal:

| Checkpoint | Full towers | Wilson 95% interval | First placement | Second placement given first |
|---|---:|---:|---:|---:|
| 40 epochs | 74/100 (74%) | 64.6–81.6% | 90/100 | 74/90 (82.2%) |
| 80 epochs | 91/100 (91%) | 83.8–95.2% | 98/100 | 91/98 (92.9%) |

Paired discordances: 19 contexts solved only by epoch 80, 2 only by epoch 40;
exact two-sided McNemar p=0.0002212524. Both the >=80/100 preliminary viability
criterion and the declared duration-gain criterion pass. Final development was
37/40 for epoch 80. The comparison took 337.7 seconds locally, including model
fitting and evaluation but excluding the original expert-data collection.

All nine epoch-80 failures timed out: two in the first placement and seven in
the second. No completed tower failed the extra 50 withdrawal steps. All 200
paired records, context order, success counts, Wilson intervals, discordances
and unchanged post-test checkpoint hashes were independently verified.

The previously fixed 91% outcome describes **one newly trained recurrent-BC
seed**, with a fixed base and explicit pair-selection/memory-reset assistance.
The task controller also executes the final open-gripper withdrawal. The 91%
score measures the combined learned-policy/controller system: movement, grasp,
transport, placement and release are learned, while block selection, task
switching, memory resets and final withdrawal are programmed. The policy sees
only the selected pair, so removing that selector does not yield autonomous
three-block behaviour. Controller-free sequencing was not trained or tested.
It is not a three-seed result, a continuation of PPO, a five-block result or a
causal ablation of memory versus normalization. Historical PPO-transfer 0/90
and these new test percentages come from different contexts and training recipes.
The controlled comparison here isolates only 40 versus 80 supervised epochs.

Artifacts: `results/three-cube-bc-epochs-seed0/summary.json`, `analysis.json`,
paired episode files, loss CSV, training log and `heldout-success.png/.svg`.
The new model and its normalization are together in
`runs/three-cube-bc-epochs-seed0/round0-epoch80.pt`. A small portable ZIP in that
folder contains the final model, config, metadata, hash record and usage README.
Keep this ZIP backed up separately; model binaries remain Git-ignored.

`results/videos-three-cube-recurrent-20261215/gru80_three_cube_development.mp4`
shows one selected successful development scene, driven by the learned GRU
without expert actions. It includes both placements and all 50 withdrawal steps.
Its metadata records the checkpoint hash, context ID, frame count and declared
controller assistance. It is a qualitative example, not another test estimate.
