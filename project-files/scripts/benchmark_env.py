"""Measure simulation throughput with different vector-worker counts (no policy or rendering)."""
from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
import time
from pathlib import Path

for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_key, '1')

import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

PROJECT_FILES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_FILES))
from agents.common import (  # noqa: E402
    available_cpus, collect_versions, load_config, make_env_fn, make_stack_config, write_json,
)
from agents.train_ppo import repo_path  # noqa: E402


def benchmark(config, workers, *, steps=1000, warmup=100, repeats=3, seed=0):
    if not workers or len(set(workers)) != len(workers) or min(workers) <= 0:
        raise ValueError('workers must be distinct positive integers')
    if steps <= 0 or warmup < 0 or repeats <= 0:
        raise ValueError('steps/repeats must be positive; warmup must be nonnegative')
    cores = min(available_cpus(), int(os.environ.get('SLURM_CPUS_PER_TASK', available_cpus())))
    if max(workers) > cores:
        raise ValueError(f'Requested workers exceed the {cores} available/allocated CPUs')
    cfg = make_stack_config(config['env'])
    payload = {
        'kind': 'simulation_throughput', 'scope': 'vsc' if os.environ.get('SLURM_JOB_ID') else 'local',
        'created_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'versions': collect_versions(), 'environment': config['env'],
        'steps_per_worker': steps, 'warmup_vector_steps': warmup, 'repeats': repeats,
        'seed': seed, 'policy': 'pregenerated_uniform_random_actions',
        'rendering': False, 'results': [],
    }
    for count in workers:
        vec = None
        started = time.perf_counter()
        try:
            factories = [make_env_fn(cfg) for _ in range(count)]
            vec = DummyVecEnv(factories) if count == 1 else SubprocVecEnv(factories, start_method='spawn')
            vec.seed(seed)
            vec.reset()
            startup = time.perf_counter() - started
            for repeat in range(repeats):
                vec.seed(seed + repeat)
                vec.reset()
                rng = np.random.default_rng(seed + repeat)
                actions = rng.uniform(-1, 1, size=(warmup + steps, count, *vec.action_space.shape)).astype(np.float32)
                for action in actions[:warmup]:
                    vec.step(action)
                began = time.perf_counter()
                for action in actions[warmup:]:
                    vec.step(action)
                elapsed = time.perf_counter() - began
                record = {
                    'workers': count, 'backend': 'dummy' if count == 1 else 'subproc_spawn',
                    'repeat': repeat, 'transitions': count * steps,
                    'seconds': elapsed, 'steps_per_second': count * steps / elapsed,
                    'startup_seconds': startup,
                }
                payload['results'].append(record)
                print(f'{count:2d} workers, repeat {repeat}: {record["steps_per_second"]:.1f} '
                      f'transitions/s (startup {startup:.2f}s)', flush=True)
        finally:
            if vec is not None:
                vec.close()
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=PROJECT_FILES / 'configs/stack_shaped.yaml')
    parser.add_argument('--workers', nargs='+', type=int, default=[1, 4, 16])
    parser.add_argument('--steps', type=int, default=1000, help='timed steps per worker per repeat')
    parser.add_argument('--warmup', type=int, default=100)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output = repo_path(args.output or f'runs/benchmarks/throughput-{stamp}.json')
    try:
        if output.exists():
            raise ValueError(f'Refusing to overwrite {output}')
        result = benchmark(load_config(repo_path(args.config)), args.workers, steps=args.steps,
                           warmup=args.warmup, repeats=args.repeats, seed=args.seed)
        write_json(output, result)
        print(f'Saved {output}')
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == '__main__':
    sys.exit(main())
