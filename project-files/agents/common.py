"""Shared helpers for training and evaluation: configs, environment factory, rollouts."""
from __future__ import annotations

import dataclasses
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

PROJECT_FILES = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_FILES.parent
if str(PROJECT_FILES) not in sys.path:
    sys.path.insert(0, str(PROJECT_FILES))

from environments.rewards import REWARD_TERMS  # noqa: E402
from environments.stacking_env import OBS_LAYOUT, StackConfig, StackingEnv  # noqa: E402

DEFAULT_EVAL_SET = PROJECT_FILES / 'evaluation' / 'eval_set_v1.json'


# ----------------------------------------------------------------------------- config
def _set_nested(tree: dict, dotted_key: str, value) -> None:
    keys = dotted_key.split('.')
    if any(not key for key in keys):
        raise ValueError(f'Invalid config key: {dotted_key!r}')
    for key in keys[:-1]:
        tree = tree.setdefault(key, {})
        if not isinstance(tree, dict):
            raise ValueError(f'Cannot traverse scalar config key: {dotted_key!r}')
    tree[keys[-1]] = value


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    """Read a YAML experiment file and apply ``section.key=value`` overrides."""
    with open(path, encoding='utf-8') as handle:
        config = yaml.safe_load(handle) or {}
    if not isinstance(config, dict):
        raise ValueError('Experiment config must be a YAML mapping')
    for section in ('env', 'ppo', 'train'):
        config.setdefault(section, {})
    config.setdefault('name', Path(path).stem)
    for item in overrides or []:
        if '=' not in item:
            raise ValueError(f"Override '{item}' must look like section.key=value")
        key, raw = item.split('=', 1)
        _set_nested(config, key.strip(), yaml.safe_load(raw))
    for section in ('env', 'ppo', 'train', 'normalize', 'eval'):
        config.setdefault(section, {})
        if not isinstance(config[section], dict):
            raise ValueError(f'{section} must be a mapping')
    return config


def make_stack_config(env_section: dict) -> StackConfig:
    """Build a StackConfig from the ``env`` section, rejecting unknown keys."""
    known = {f.name for f in dataclasses.fields(StackConfig)}
    unknown = sorted(set(env_section) - known)
    if unknown:
        raise ValueError(f'Unknown env settings: {unknown}')
    values = {k: tuple(v) if isinstance(v, list) else v for k, v in env_section.items()}
    config = StackConfig(**values)
    config.validate()
    return config


def make_env_fn(config: StackConfig, render_mode=None):
    """Picklable environment factory for SubprocVecEnv workers."""
    def _init():
        return StackingEnv(config=config, render_mode=render_mode)
    return _init


# ------------------------------------------------------------------------ provenance
def available_cpus() -> int:
    """CPU cores this process may use (respects a SLURM cgroup on Linux)."""
    if hasattr(os, 'sched_getaffinity'):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def git_commit() -> str | None:
    try:
        out = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO_ROOT, check=True,
                             capture_output=True, text=True, timeout=10)
        dirty = subprocess.run(['git', 'status', '--porcelain'], cwd=REPO_ROOT, check=True,
                               capture_output=True, text=True, timeout=10)
        return out.stdout.strip() + (' (uncommitted changes)' if dirty.stdout.strip() else '')
    except (OSError, subprocess.SubprocessError):
        return None


def collect_versions() -> dict:
    import gymnasium
    import mujoco
    versions = {
        'python': platform.python_version(), 'platform': platform.platform(),
        'hostname': platform.node(), 'numpy': np.__version__,
        'gymnasium': gymnasium.__version__, 'mujoco': mujoco.__version__,
        'cpus_available': available_cpus(),
        'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
        'slurm_partition': os.environ.get('SLURM_JOB_PARTITION'),
        'git_commit': git_commit(),
    }
    from importlib.metadata import PackageNotFoundError, version
    for package in ('dm-control', 'gym-aloha', 'PyYAML', 'tensorboard', 'imageio'):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    try:
        dependency = subprocess.run(
            ['git', '-C', str(REPO_ROOT / 'gym-aloha'), 'rev-parse', 'HEAD'],
            check=True, capture_output=True, text=True, timeout=10)
        versions['gym_aloha_commit'] = dependency.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        versions['gym_aloha_commit'] = None
    try:
        import stable_baselines3
        import torch
        versions['torch'] = torch.__version__
        versions['stable_baselines3'] = stable_baselines3.__version__
    except ImportError:
        pass
    return versions


def write_json(path: Path, payload) -> None:
    def _default(value):
        if isinstance(value, (np.floating, np.integer, np.bool_)):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, Path):
            return str(value)
        raise TypeError(f'Cannot serialise {type(value)}')
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as handle:
        json.dump(payload, handle, indent=2, default=_default)
        handle.write('\n')


# ----------------------------------------------------------------- held-out evaluation
def load_eval_set(path: str | Path = DEFAULT_EVAL_SET) -> dict:
    with open(path, encoding='utf-8') as handle:
        data = json.load(handle)
    poses = np.asarray(data['poses'], dtype=np.float64)
    if poses.ndim != 2 or poses.shape[1] not in (7, 9) or not len(poses):
        raise ValueError('Evaluation set must contain poses of 7 values (xyz + quaternion) '
                         'or 9 values (+ target x, y)')
    if not np.all(np.isfinite(poses)) or not np.allclose(
            np.linalg.norm(poses[:, 3:7], axis=1), 1.0, atol=1e-5):
        raise ValueError('Evaluation poses must be finite with unit quaternions')
    data['poses'] = poses
    return data


def rollout(env: StackingEnv, act, pose, *, frames: list | None = None) -> dict:
    """Run one episode from a fixed cube pose with ``act(obs) -> action``."""
    obs, _ = env.reset(options={'movable_pose': pose})
    total, info = 0.0, {}
    terminated = truncated = False
    while not (terminated or truncated):
        obs, reward, terminated, truncated, info = env.step(act(obs))
        total += reward
        if frames is not None:
            frames.append(env.render())
    record = {
        'success': bool(info['is_success']), 'return': total, 'steps': info['ep_steps'],
        'max_stage': info['ep_max_stage'], 'final_xy_error': info['ep_final_xy_error'],
        'final_cube_height': info['cube_height'], 'failure': info.get('failure'),
        'start_xy': [float(pose[0]), float(pose[1])],
    }
    for term in REWARD_TERMS:
        record[f'mean_{term}'] = info[f'ep_mean_{term}']
    return record


def summarise(records: list[dict], success_stage: int) -> dict:
    """Aggregate metrics over episodes. These names are the project's metric definitions."""
    if not records:
        raise ValueError('Cannot summarise an empty evaluation set')
    successes = [r for r in records if r['success']]
    summary = {
        'episodes': len(records),
        'success_rate': len(successes) / len(records),
        'mean_return': float(np.mean([r['return'] for r in records])),
        'mean_max_stage': float(np.mean([r['max_stage'] for r in records])),
        # Fraction of episodes that at least grasped the cube (stage >= 1).
        'grasp_rate': float(np.mean([r['max_stage'] >= 1 for r in records])),
        'mean_steps_to_success': (float(np.mean([r['steps'] for r in successes]))
                                  if successes else None),
        'failures': int(sum(r['failure'] is not None for r in records)),
        'success_stage': success_stage,
    }
    for term in REWARD_TERMS:
        summary[f'mean_{term}'] = float(np.mean([r[f'mean_{term}'] for r in records]))
    return summary


def evaluate_on_poses(env: StackingEnv, act, poses, *, on_episode_start=None) -> tuple[dict, list]:
    records = []
    for pose in poses:
        if on_episode_start is not None:
            on_episode_start()
        records.append(rollout(env, act, pose))
    return summarise(records, env.success_stage), records


def sb3_actor(model, vec_normalize=None, deterministic: bool = True):
    """Wrap an SB3 model as ``act(obs)`` for a single un-normalised environment."""
    def act(obs):
        if vec_normalize is not None:
            obs = vec_normalize.normalize_obs(obs)
        action, _ = model.predict(obs, deterministic=deterministic)
        return action
    return act


__all__ = [
    'DEFAULT_EVAL_SET', 'OBS_LAYOUT', 'PROJECT_FILES', 'REPO_ROOT', 'REWARD_TERMS',
    'StackConfig', 'StackingEnv', 'available_cpus', 'collect_versions', 'evaluate_on_poses',
    'load_config', 'load_eval_set', 'make_env_fn', 'make_stack_config', 'rollout',
    'sb3_actor', 'summarise', 'write_json',
]
