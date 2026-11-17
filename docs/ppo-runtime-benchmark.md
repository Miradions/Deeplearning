# Complete PPO runtime: 4 versus 16 CPU workers

Submit `sbatch benchmark-ppo.slurm` from the VSC project root. This measures
policy inference, simulation collection, normalization/IPC/GAE and PPO optimization,
unlike the earlier simulation-only benchmark. No research checkpoint is modified.
Timing-only adapted policies are discarded, not reported as learning experiments.

One 16-core allocation runs 4 and 16 workers serially, three repeats each, reversing
order on alternate repeats. Each starts from the same source best policy and
normalizer (seed 2, job 62733308); each paired repeat uses the same fresh seed and
optimizer. Budget: 65,536 aggregate transitions per run, 2,048 per rollout,
batch size 256, ten epochs and one Torch thread on CPU. Four workers use 512 steps
per environment; sixteen use 128. Target-KL stopping is disabled for this benchmark
only so optimizer workload stays fixed. This is not a proposed research setting.

Results separate setup, collection and optimization and report learning throughput
and setup-plus-learning duration. Evaluation callbacks, checkpoints and rendering
are excluded from timed learning. Main output is `runs/benchmarks/ppo-runtime-JOB.json`.
Metadata includes versions, source, configuration, actual transitions and caveats.

More workers change per-environment trajectory lengths and GAE bootstrapping even
when aggregate rollout size is matched. Speed results do not establish equal sample
efficiency, learned quality or the best hyperparameters. Smaller-worker runs still
reserve all 16 cores in this measurement; do not claim measured four-core billing.
Queue wait is not included. A GPU comparison would be a separate next measurement,
not an assumption that moving the network to CUDA moves MuJoCo physics to GPU.

Local smoke validation runs 1 and 2 spawned workers with 64 transitions and matches
the 32-transition rollout. These tiny engineering timings are not VSC evidence.
