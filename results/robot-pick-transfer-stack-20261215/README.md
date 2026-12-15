# Robot pick, carry and stack screenshots

`pick_carry_stack_sequence.png` is a 3840 x 1344 poster-ready three-panel figure.
SVG and PDF versions are included, along with three individual 1280 x 960 PNGs.

All panels are native MuJoCo renders from one successful deterministic rollout
of the original actor-ramp-400 PPO-from-BC policy, seed 1. They show grasp/lift
at 0.34 s, transfer at 0.52 s and a stable released stack at 1.08 s. The last
state passes the actual environment success detector. No scripted expert or
post-success withdrawal controller supplies actions in this two-block example.

The actor and saved normalizer match archived SHA-256 provenance. Pose context
0 comes from the already exposed `three_cube_diagnostic_v1` set; only its first
movable/target pair is used in the ordinary two-cube environment. This is a
selected qualitative example, not another success-rate estimate or fresh test.

Camera and render resolution were changed to show the active arm. Rendering
does not alter model actions or block/arm positions. No generative image model
was used. The composite adds only labels, timing captions and vector arrows;
its simulator panels are unchanged. Metadata records model/normalizer hashes,
pose-set hash, selected states, camera parameters and output hashes.

Suggested caption: "Learned two-block manipulation: grasp and lift, transfer,
then stack and release. Actual MuJoCo frames from one PPO-from-BC rollout."
