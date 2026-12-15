# Three-block exploratory extension: wording for the poster/report

## Short poster text

> **Exploratory three-block stacking.** A recurrent imitation policy trained on
> scripted demonstrations completed **91/100 stable three-block towers** on a
> fresh held-out set (95% Wilson CI: 83.8–95.2%). A matched 40-epoch checkpoint
> scored 74/100; 80 epochs improved the paired result (exact McNemar p=0.000221).
> This is one training seed with a fixed base and a controller that selects the
> next block/target. Success includes release and one second of stability while
> withdrawing the gripper. Further seed replication remains future work.

## Report amendment paragraph

After the original two-block study, we tested sequential reuse of the three
frozen PPO policies on 30 randomized contexts per seed. All completed the first
placement, but no full tower succeeded (0/90 descriptive seed-episodes). We
then trained a separate recurrent behaviour-cloning policy from demonstrations
of both placement heights. A GRU with 128 hidden units consumed the same
51-dimensional observation; xyz actions used squared-error supervision and the
gripper used binary cross-entropy. An auxiliary expert-phase classifier was used
only during training. Fresh normalization moments were fitted on training
episodes and frozen. Of 400 expert rollouts, 363 completed both placements;
whole tower episodes were split 80/20 before fitting.

An initial per-step mixed-control DAgger extension reduced 29/40 development
success to 0/40 and ended at 0/100 on its reserved test; we preserve that negative
finding. Based only on development evidence, a separate preregistered comparison
held architecture, data, normalization, initialization and optimizer trajectory
fixed while comparing 40 versus 80 supervised epochs. Both checkpoints were
saved and hashed before a fresh paired 100-context test. They scored 74/100 and
91/100, respectively (19 epoch-80-only and 2 epoch-40-only successes; exact
two-sided McNemar p=0.000221). Every success included both placements and 50
additional stable withdrawal steps. The 80-epoch model's nine failures comprised
two first-placement and seven second-placement timeouts.

The extension demonstrates learned three-block stacking under explicit pair
selection and a static blue base, with randomized starts for all cubes. It does
not establish autonomy in selecting blocks, robustness across training seeds,
five-block stacking, real-robot transfer or a causal benefit of memory alone.
Its percentages should not be treated as an equal-budget controlled comparison
against historical PPO results on different contexts. This experiment was
started after the outage and is labelled exploratory; the TA's allowance for
delayed original final scores is not assumed to be blanket approval of new work.

## Presentation artifacts

- Figure: `results/three-cube-bc-epochs-seed0/heldout-success.svg` (vector) or `.png`.
- Video: `results/videos-three-cube-recurrent-20261215/gru80_three_cube_development.mp4`.
- Still frame: `results/videos-three-cube-recurrent-20261215/three_cube_final.png`.
- Quantitative evidence: `results/three-cube-bc-epochs-seed0/summary.json` and paired records.
- Protocol: `docs/three-cube-bc-epochs.md`; failed pilot: `docs/three-cube-recurrent-pilot.md`.
