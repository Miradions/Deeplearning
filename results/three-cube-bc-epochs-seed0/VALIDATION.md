# Independent result and engineering validation

- 200 paired held-out episode records: ordered contexts 0–99 for each checkpoint.
- Recomputed full success counts: 74/100 at epoch 40, 91/100 at epoch 80.
- Every recorded full success has two successful placements, stable upper/lower
  links and 50/50 stable withdrawal steps.
- Recomputed Wilson intervals and paired discordances (19 epoch-80-only,
  2 epoch-40-only), exact McNemar p=0.00022125244140625.
- Both checkpoint SHA-256 values match the hash lock written before evaluation;
  files remain unchanged after testing.
- Original expert corpus hash, whole-scene split and reconstructed normalization
  match the first pilot. New development/test starts are disjoint from corpus
  starts and each other.
- New checkpoint/normalizer roundtrip, memory reset, actual miniature gradient
  training/snapshot and four three-cube physical regressions pass.
- Full project unittest suite: 70 run, 69 pass, one pre-existing OOD fixture
  error (its one-step episodes cannot pass its required expert feasibility gate).
  No new test failure. Full local log: `.review-teammate/three-cube-trained-full-tests.log`.
- Selected development video independently replayed the 80-epoch model with no
  expert actions, completing both placements and every withdrawal step. Video
  metadata links the exact model hash and context.

This evidence is one recurrent-BC model seed. The prior BC/DAgger failure and
the original frozen-PPO transfer failures are retained in separate archives.
