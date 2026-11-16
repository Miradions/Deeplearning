"""Train PPO on ALOHA lift/stack tasks; save configuration, metrics and checkpoints."""
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import hashlib
import json
import math
import os
import signal
import sys
import time
from pathlib import Path

# Set before importing numerical libraries, including in spawned simulation workers.
for _thread_var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_thread_var, '1')

import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor, VecNormalize

PROJECT_FILES = Path(__file__).resolve().parents[1]
if str(PROJECT_FILES) not in sys.path:
    sys.path.insert(0, str(PROJECT_FILES))

from agents.callbacks import HeldOutEvalCallback, RewardTermLogger  # noqa: E402
from agents.common import (  # noqa: E402
    DEFAULT_EVAL_SET, REPO_ROOT, StackConfig, available_cpus, collect_versions, load_config,
    load_eval_set, make_env_fn, make_stack_config, write_json,
)


def repo_path(value) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (REPO_ROOT / path).resolve()


def validate_config(config: dict) -> None:
    """Fail before starting workers or creating run files on misspelled/invalid options."""
    allowed = {
        'name': None,
        'env': {field.name for field in dataclasses.fields(StackConfig)},
        'ppo': {'learning_rate', 'n_steps', 'batch_size', 'n_epochs', 'gamma', 'gae_lambda',
                'clip_range', 'ent_coef', 'vf_coef', 'max_grad_norm', 'target_kl', 'policy_kwargs'},
        'train': {'seeds', 'total_timesteps', 'n_envs', 'vec_env', 'torch_threads', 'device',
                  'checkpoint_freq', 'output_dir'},
        'normalize': {'norm_obs', 'norm_reward', 'clip_obs', 'clip_reward', 'epsilon'},
        'eval': {'path', 'episodes', 'freq'},
    }
    if set(config) - set(allowed):
        raise ValueError(f'Unknown config sections: {sorted(set(config) - set(allowed))}')
    if not isinstance(config.get('name'), str) or not config['name'].strip():
        raise ValueError('name must be a nonempty string')
    for section, keys in allowed.items():
        if keys is not None and set(config[section]) - keys:
            raise ValueError(f'Unknown {section} settings: {sorted(set(config[section]) - keys)}')
    make_stack_config(config['env'])
    train, ppo = config['train'], config['ppo']
    for key in ('n_envs', 'total_timesteps', 'checkpoint_freq', 'torch_threads'):
        value = train.get(key)
        if type(value) is not int or value <= 0:
            raise ValueError(f'train.{key} must be a positive integer')
    seeds = train.get('seeds')
    if (not isinstance(seeds, list) or not seeds
            or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError('train.seeds must be a nonempty list of distinct uint32 seeds')
    if train.get('vec_env') not in ('dummy', 'subproc'):
        raise ValueError('train.vec_env must be dummy or subproc')
    n_steps, batch = ppo.get('n_steps', 2048), ppo.get('batch_size', 64)
    if type(n_steps) is not int or n_steps < 2 or type(batch) is not int or batch < 2:
        raise ValueError('ppo.n_steps and ppo.batch_size must be integers >= 2')
    if (n_steps * train['n_envs']) % batch:
        raise ValueError('ppo.batch_size must divide ppo.n_steps * train.n_envs')
    if type(ppo.get('n_epochs', 10)) is not int or ppo.get('n_epochs', 10) <= 0:
        raise ValueError('ppo.n_epochs must be a positive integer')
    if not 0 < ppo.get('gamma', 0.99) <= 1 or ppo.get('learning_rate', 0.0003) <= 0:
        raise ValueError('ppo.gamma must be in (0, 1] and learning_rate must be positive')
    for key in ('episodes', 'freq'):
        if type(config['eval'].get(key)) is not int or config['eval'][key] <= 0:
            raise ValueError(f'eval.{key} must be a positive integer')
    for key in ('norm_obs', 'norm_reward'):
        if type(config['normalize'].get(key)) is not bool:
            raise ValueError(f'normalize.{key} must be a boolean')
    for key in ('clip_obs', 'clip_reward', 'epsilon'):
        if key in config['normalize'] and config['normalize'][key] <= 0:
            raise ValueError(f'normalize.{key} must be positive')
    allocation = int(os.environ.get('SLURM_CPUS_PER_TASK', available_cpus()))
    if train['n_envs'] > allocation or train['torch_threads'] > allocation:
        raise ValueError(f'Requested workers/threads exceed the {allocation} allocated CPUs')


def source_files(source: Path, *, transfer: bool, checkpoint_steps: int | None):
    if checkpoint_steps is not None:
        if transfer:
            raise ValueError('--checkpoint-steps is only for --resume')
        model = source / 'checkpoints' / f'ppo_{checkpoint_steps}_steps.zip'
        stats = source / 'checkpoints' / f'ppo_vecnormalize_{checkpoint_steps}_steps.pkl'
    elif transfer and (source / 'best_model.zip').exists():
        model, stats = source / 'best_model.zip', source / 'best_vecnormalize.pkl'
    else:
        model, stats = source / 'final_model.zip', source / 'vecnormalize.pkl'
    for path in (model, stats, source / 'config.yaml'):
        if not path.is_file():
            raise ValueError(f'Missing saved training artifact: {path}')
    return model, stats


def run_training(config: dict, *, seed: int, run_dir: Path | None = None,
                 resume: Path | None = None, init_from: Path | None = None,
                 checkpoint_steps: int | None = None) -> Path:
    validate_config(config)
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError('seed must be a uint32 integer')
    if resume is not None and init_from is not None:
        raise ValueError('Choose resume or init_from, not both')
    if checkpoint_steps is not None and (resume is None or checkpoint_steps <= 0):
        raise ValueError('checkpoint_steps needs resume and a positive step count')
    env_config = make_stack_config(config['env'])
    eval_path = repo_path(config['eval'].get('path', DEFAULT_EVAL_SET))
    eval_data = load_eval_set(eval_path)
    if config['eval']['episodes'] > len(eval_data['poses']):
        raise ValueError('eval.episodes exceeds the size of the fixed evaluation set')
    # A dataset belongs to a particular geometry; do not silently reuse it after changing cubes.
    if not math.isclose(eval_data['nominal_pose'][2],
                        env_config.table_z + env_config.cube_edge / 2, abs_tol=1e-5):
        raise ValueError('Evaluation set cube height does not match the configured geometry')
    geometry = eval_data.get('geometry', {})
    for key in ('cube_edge', 'table_z', 'target_xyz'):
        if key in geometry and geometry[key] != getattr(env_config, key):
            if key != 'target_xyz' or tuple(geometry[key]) != env_config.target_xyz:
                raise ValueError(f'Evaluation set {key} does not match the configured geometry')
    source = resume or init_from
    model_path = stats_path = None
    if source is not None:
        source = repo_path(source)
        model_path, stats_path = source_files(
            source, transfer=init_from is not None, checkpoint_steps=checkpoint_steps)
        previous = load_config(source / 'config.yaml')
        old_env = make_stack_config(previous['env'])
        if old_env.action_mode != env_config.action_mode:
            raise ValueError('Source and destination action modes must match')
        if previous['normalize'] != config['normalize']:
            raise ValueError('Source and destination normalization settings must match')
        if resume is not None and (old_env != env_config or previous['ppo'] != config['ppo']):
            raise ValueError('Resume requires identical env/PPO settings; use --init-from for transfer')
        if init_from is not None and previous['ppo'].get('policy_kwargs') != config['ppo'].get('policy_kwargs'):
            raise ValueError('Transfer requires matching policy_kwargs/network architecture')
        if resume is not None:
            source_metadata = json.loads((source / 'metadata.json').read_text(encoding='utf-8'))
            if source_metadata['seed'] != seed:
                raise ValueError('Resume requires the original seed')
            if (source / 'eval_set.json').read_bytes() != eval_path.read_bytes():
                raise ValueError('Resume requires the original fixed evaluation set')
    if run_dir is None:
        stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        safe_name = ''.join(ch if ch.isalnum() or ch in '-_' else '_' for ch in config['name'])
        run_dir = repo_path(config['train'].get('output_dir', 'runs')) / f'{safe_name}_seed{seed}_{stamp}'
    run_dir = repo_path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=False)
    with open(run_dir / 'config.yaml', 'w', encoding='utf-8') as handle:
        yaml.safe_dump(config, handle, sort_keys=False)
    # Copy the exact evaluation data used, not a mutable path reference.
    (run_dir / 'eval_set.json').write_bytes(eval_path.read_bytes())
    metadata = {
        'seed': seed, 'config': config, 'versions': collect_versions(),
        'source_run': str(source) if source else None,
        'source_model': str(model_path) if model_path else None,
        'mode': 'resume' if resume else 'transfer' if init_from else 'fresh',
        'eval_sha256': hashlib.sha256(eval_path.read_bytes()).hexdigest(),
        'eval_episodes': config['eval']['episodes'],
        'started_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    write_json(run_dir / 'metadata.json', metadata)
    print(f'RUN_DIR={run_dir}', flush=True)
    torch.set_num_threads(config['train']['torch_threads'])
    vec = evaluator = model = None
    status = 'failed'
    began = time.perf_counter()
    initial_steps = 0
    try:
        factories = [make_env_fn(env_config) for _ in range(config['train']['n_envs'])]
        if config['train']['vec_env'] == 'subproc':
            vec = SubprocVecEnv(factories, start_method='spawn')
        else:
            vec = DummyVecEnv(factories)
        vec = VecMonitor(vec, filename=str(run_dir / 'episodes.csv'),
                         info_keywords=('is_success', 'ep_max_stage'))
        if stats_path is not None:
            vec = VecNormalize.load(str(stats_path), vec)
            vec.training = True
        else:
            vec = VecNormalize(vec, gamma=config['ppo'].get('gamma', 0.99), **config['normalize'])
        vec.seed(seed)
        model_options = dict(config['ppo'], device=config['train'].get('device', 'cpu'),
                             seed=seed, verbose=1)
        if resume is not None:
            model = PPO.load(str(model_path), env=vec, device=model_options['device'])
            model.set_random_seed(seed)
        else:
            model = PPO('MlpPolicy', vec, **model_options)
            if init_from is not None:
                old = PPO.load(str(model_path), device=model_options['device'])
                model.policy.load_state_dict(old.policy.state_dict())
                del old
        initial_steps = model.num_timesteps
        model.set_logger(configure(str(run_dir), ['stdout', 'csv', 'tensorboard']))
        evaluator = HeldOutEvalCallback(
            env_config, eval_data['poses'][:config['eval']['episodes']],
            config['eval']['freq'], run_dir, nominal_pose=eval_data['nominal_pose'])
        checkpoint = CheckpointCallback(
            save_freq=max(1, math.ceil(config['train']['checkpoint_freq'] / vec.num_envs)),
            save_path=str(run_dir / 'checkpoints'), name_prefix='ppo', save_vecnormalize=True)
        model.learn(
            total_timesteps=config['train']['total_timesteps'],
            callback=[RewardTermLogger(4 if env_config.task == 'stack' else 2),
                      checkpoint, evaluator],
            reset_num_timesteps=resume is None, log_interval=1)
        status = 'complete'
    except KeyboardInterrupt:
        status = 'interrupted'
        print('Interrupted: saving the current model and normalization statistics.', flush=True)
    finally:
        # Persist the matching pair even for an interrupted/failed run after model creation.
        try:
            if model is not None:
                model.save(run_dir / 'final_model')
                vec.save(str(run_dir / 'vecnormalize.pkl'))
            write_json(run_dir / 'summary.json', {
                'status': status, 'initial_timesteps': initial_steps,
                'timesteps': model.num_timesteps if model else 0,
                'requested_additional_timesteps': config['train']['total_timesteps'],
                'wall_seconds': time.perf_counter() - began,
                'evaluation_seconds': evaluator.eval_seconds if evaluator else 0.0,
                'run_dir': str(run_dir),
            })
        finally:
            if evaluator is not None:
                evaluator.close()
            if vec is not None:
                vec.close()
            if model is not None:
                model.logger.close()
    if status == 'interrupted':
        raise KeyboardInterrupt
    return run_dir


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument('--seed', type=int)
    seeds.add_argument('--seed-index', type=int, help='index into train.seeds, for SLURM arrays')
    parser.add_argument('--set', action='append', default=[], metavar='SECTION.KEY=VALUE')
    parser.add_argument('--run-dir', type=Path, help='new, non-existing output directory')
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--resume', type=Path, help='continue optimizer/timestep state from a run')
    source.add_argument('--init-from', type=Path, help='transfer weights and observation stats; new optimizer')
    parser.add_argument('--checkpoint-steps', type=int, help='resume a periodic checkpoint instead of final')
    args = parser.parse_args(argv)
    try:
        config = load_config(repo_path(args.config), args.set)
        validate_config(config)
        index = 0 if args.seed_index is None else args.seed_index
        if args.seed is None and not 0 <= index < len(config['train']['seeds']):
            raise ValueError('seed-index is outside train.seeds')
        seed = args.seed if args.seed is not None else config['train']['seeds'][index]
        if args.resume is not None and args.seed is None and args.seed_index is None:
            seed = json.loads((repo_path(args.resume) / 'metadata.json').read_text(encoding='utf-8'))['seed']
        def stop_training(signum, frame):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, stop_training)
        run_training(config, seed=seed, run_dir=args.run_dir, resume=args.resume,
                     init_from=args.init_from, checkpoint_steps=args.checkpoint_steps)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == '__main__':
    sys.exit(main())
