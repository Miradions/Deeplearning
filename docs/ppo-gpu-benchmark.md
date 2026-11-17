# Same-node CPU versus A100 PPO benchmark

Submit `sbatch benchmark-ppo-gpu.slurm` from the VSC project root. The launcher
requests one full GPU on `gpu_a100_debug`, 16 CPU cores and a 20-minute limit.
This partition is documented for short GPU tests; course account access, quota
and availability are checked by SLURM, not assumed by this file.

Official resource guide: https://docs.vscentrum.be/leuven/wice_quick_start.html

CPU and CUDA runs share the same allocated node, worker count (16), source policy,
normalizer, aggregate rollout (2,048), budget (65,536), batch (256), epochs (10)
and repeat seeds. Three repeats alternate ordering. Target KL is disabled only
for this fixed-workload timing benchmark. Simulation remains CPU MuJoCo with
headless OSMesa; selecting CUDA moves the policy computations, not the physics.

Collection/optimization timings synchronize CUDA at boundaries. GPU device name
and driver information are logged. A missing CUDA device fails explicitly rather
than silently benchmarking CPU twice. Results record the actual selected device.
Models created for timing are discarded; saved research policies are not modified.

Compare same-node CPU versus CUDA results, not only CUDA versus the earlier CPU
node: different host CPUs would confound attribution. Setup and learning timing
are separate. No rendering, validation or checkpoint writes are included inside
timed learning. GPU data movement and small-policy overhead may outweigh faster
optimization. A timing gain does not prove equal learned quality or lower credit
cost; both require separate evidence. The full allocation is billed/reserved for
both CPU and CUDA phases, so CPU-only billing cannot be inferred from this job.

Local validation covers the CPU path with spawned workers and matching budgets,
CUDA synchronization dispatch with a mock, and explicit refusal when CUDA is
requested without a device. Local CUDA hardware is unavailable; actual CUDA
execution and VSC module compatibility must be verified by the allocated job.
