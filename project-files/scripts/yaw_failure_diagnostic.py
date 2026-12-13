"""Prepare and batch-evaluate the approved yaw-failure diagnostic.

Prepare the locked matched pose set once, commit it, then evaluate all checkpoints
in one process:

    python project-files/scripts/yaw_failure_diagnostic.py prepare \
        --config project-files/configs/bc_stack_both_yaw.yaml \
        --output project-files/evaluation/stack_yaw_diagnostic_pairs_v1.json
    python project-files/scripts/yaw_failure_diagnostic.py evaluate \
        --eval-set project-files/evaluation/stack_yaw_diagnostic_pairs_v1.json \
        --output-dir results/yaw-failure-diagnostic \
        yaw_bc_s0=RUN_DIR ... zero_ppo_s2=RUN_DIR

The evaluator requires all 12 BC/final-PPO checkpoints and scores them, plus the
scripted expert, on the same 50 zero-yaw / 50 matched random-yaw starts.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import hashlib
import json
import math
import re
import sys
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

PROJECT_FILES = Path(__file__).resolve().parents[1]
if str(PROJECT_FILES) not in sys.path:
    sys.path.insert(0, str(PROJECT_FILES))

from agents.statistics import exact_mcnemar, wilson  # noqa: E402
from agents.inference import load_sb3_policy_for_inference  # noqa: E402

if TYPE_CHECKING:
    from agents.common import StackingEnv

CONTEXT_SEED = 20261208
YAW_SEED = 20261209
N_CONTEXTS = 50
YAW_HALF_RANGE = 0.7853981633974483
RUN_LABELS = tuple(
    f'{arm}_{method}_s{seed}'
    for arm in ('yaw', 'zero')
    for method in ('bc', 'ppo')
    for seed in range(3)
)
LABEL_RE = re.compile(r'^(yaw|zero)_(bc|ppo)_s([0-2])$')
def build_paired_pose_set(config: dict, *, count: int = N_CONTEXTS) -> dict:
    """Create reproducible position/target contexts with paired zero and random yaw."""
    from agents.common import make_stack_config
    from environments.stacking_env import sample_start

    if type(count) is not int or count <= 0:
        raise ValueError('Context count must be a positive integer')
    context_seed, yaw_seed = CONTEXT_SEED, YAW_SEED
    env_config = make_stack_config(config['env'])
    yaw_limit = float(env_config.spawn_yaw_jitter)
    if not 0.0 < yaw_limit <= math.pi:
        raise ValueError('The source config must declare a positive yaw range')

    context_rng = np.random.default_rng(context_seed)
    yaw_rng = np.random.default_rng(yaw_seed)
    fixed_orientation_config = dataclasses.replace(env_config, spawn_yaw_jitter=0.0)
    pairs = []
    for context_id in range(count):
        context = sample_start(fixed_orientation_config, context_rng)
        yaw = float(yaw_rng.uniform(-yaw_limit, yaw_limit))
        zero_pose = context.copy()
        zero_pose[3:7] = (1.0, 0.0, 0.0, 0.0)
        random_pose = context.copy()
        random_pose[3:7] = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
        for pose in (zero_pose, random_pose):
            pose[:3] = np.round(pose[:3], 8)
            pose[3:7] = np.round(pose[3:7], 8)
            pose[7:9] = np.round(pose[7:9], 8)
        pairs.append({
            'context_id': context_id,
            'zero_yaw_pose': zero_pose.tolist(),
            'random_yaw_pose': random_pose.tolist(),
            'random_yaw_rad': yaw,
        })

    payload = {
        'name': 'stack_yaw_diagnostic_pairs_v1',
        'created': dt.date.today().isoformat(),
        'description': (
            'Fifty matched both-cube position/target contexts, each evaluated at zero '
            'movable-cube yaw and one independently sampled yaw in the declared range.'
        ),
        'generator': {
            'context_seed': context_seed,
            'yaw_seed': yaw_seed,
            'n_contexts': count,
            'jitter_x': list(env_config.spawn_xy_jitter),
            'target_jitter_xy': list(env_config.target_xy_jitter),
            'yaw_half_range_rad': yaw_limit,
            'min_separation': env_config.min_cube_separation,
            'pose_format': 'x, y, z, qw, qx, qy, qz, target_x, target_y',
        },
        'geometry': {
            'cube_edge': env_config.cube_edge,
            'table_z': env_config.table_z,
            'target_xyz': list(env_config.target_xyz),
        },
        'pairs': pairs,
        'poses': [
            pose
            for pair in pairs
            for pose in (pair['zero_yaw_pose'], pair['random_yaw_pose'])
        ],
    }
    validate_paired_pose_set(payload, env_config)
    return payload


def validate_paired_pose_set(payload: dict, env_config, *, expected_count: int | None = None) -> None:
    """Reject malformed or mismatched diagnostic starts before any simulator use."""
    generator = payload.get('generator', {})
    pairs = payload.get('pairs')
    if not isinstance(generator, dict) or not isinstance(pairs, list) or not pairs:
        raise ValueError('Diagnostic pose set must contain matched pairs')
    count = int(generator.get('n_contexts', -1))
    if count != len(pairs) or (expected_count is not None and count != expected_count):
        raise ValueError(f'Expected {expected_count or count} matched contexts, found {len(pairs)}')
    context_seed, yaw_seed = generator.get('context_seed'), generator.get('yaw_seed')
    if (type(context_seed) is not int or type(yaw_seed) is not int
            or not 0 <= context_seed < 2**32 or not 0 <= yaw_seed < 2**32):
        raise ValueError('Diagnostic generator seeds must be uint32 integers')
    if (context_seed, yaw_seed) != (CONTEXT_SEED, YAW_SEED):
        raise ValueError('Diagnostic pose set must use its reserved context/yaw seeds')
    if not np.isclose(generator.get('yaw_half_range_rad', np.nan),
                      env_config.spawn_yaw_jitter, atol=1e-12):
        raise ValueError('Diagnostic yaw range differs from the declared environment config')
    if (not np.allclose(generator.get('jitter_x', []), env_config.spawn_xy_jitter, atol=1e-12)
            or not np.allclose(generator.get('target_jitter_xy', []),
                               env_config.target_xy_jitter, atol=1e-12)
            or not np.isclose(generator.get('min_separation', np.nan),
                              env_config.min_cube_separation, atol=1e-12)):
        raise ValueError('Diagnostic position ranges differ from the declared environment config')
    poses = np.asarray(payload.get('poses'), dtype=np.float64)
    if poses.shape != (2 * count, 9) or not np.isfinite(poses).all():
        raise ValueError('Diagnostic poses must contain two finite nine-value starts per context')
    if not np.allclose(np.linalg.norm(poses[:, 3:7], axis=1), 1.0, atol=1e-5):
        raise ValueError('Diagnostic poses must have unit quaternions')

    seen_contexts = set()
    flattened = []
    for index, pair in enumerate(pairs):
        if not isinstance(pair, dict):
            raise ValueError(f'Context {index} must be a mapping')
        if pair.get('context_id') != index:
            raise ValueError('Context IDs must be ordered and contiguous from zero')
        zero = np.asarray(pair.get('zero_yaw_pose'), dtype=np.float64)
        random = np.asarray(pair.get('random_yaw_pose'), dtype=np.float64)
        if zero.shape != (9,) or random.shape != (9,):
            raise ValueError('Each matched start must have nine values')
        if not np.all(np.isfinite(zero)) or not np.all(np.isfinite(random)):
            raise ValueError('Matched starts must contain only finite values')
        if not np.allclose(zero[3:7], [1.0, 0.0, 0.0, 0.0], atol=1e-6):
            raise ValueError('The control pose must have zero movable-cube yaw')
        if not (np.allclose(zero[:3], random[:3], atol=1e-8)
                and np.allclose(zero[7:9], random[7:9], atol=1e-8)):
            raise ValueError(f'Context {index} does not match in cube and target positions')
        if not np.allclose(random[4:6], 0.0, atol=1e-8):
            raise ValueError('Randomized starts may vary yaw only, not roll or pitch')
        yaw = 2.0 * math.atan2(float(random[6]), float(random[3]))
        if abs(yaw) > env_config.spawn_yaw_jitter + 1e-6:
            raise ValueError(f'Context {index} yaw is outside the configured range')
        if not np.isclose(yaw, pair.get('random_yaw_rad', np.nan), atol=1e-5):
            raise ValueError(f'Context {index} recorded yaw does not match its quaternion')
        jx, jy = env_config.spawn_xy_jitter
        tx, ty = env_config.target_xy_jitter
        if (abs(zero[0] - env_config.movable_xyz[0]) > jx + 1e-6
                or abs(zero[1] - env_config.movable_xyz[1]) > jy + 1e-6
                or abs(zero[7] - env_config.target_xyz[0]) > tx + 1e-6
                or abs(zero[8] - env_config.target_xyz[1]) > ty + 1e-6):
            raise ValueError(f'Context {index} is outside the declared position ranges')
        if np.hypot(zero[0] - zero[7], zero[1] - zero[8]) < env_config.min_cube_separation - 1e-6:
            raise ValueError(f'Context {index} violates minimum cube separation')
        key = tuple(np.round(np.concatenate((zero[:3], zero[7:9])), 8))
        if key in seen_contexts:
            raise ValueError('Diagnostic set contains duplicate position/target contexts')
        seen_contexts.add(key)
        flattened.extend((zero.tolist(), random.tolist()))

    if not np.allclose(poses, np.asarray(flattened), atol=1e-10):
        raise ValueError('Flat poses must match the ordered matched-pair records')


def parse_run_specs(specs: list[str]) -> dict[str, Path]:
    """Parse and require the complete 12-checkpoint comparison matrix."""
    runs = {}
    for spec in specs:
        label, separator, value = spec.partition('=')
        if not separator or not value or not LABEL_RE.fullmatch(label):
            raise ValueError(f'Invalid checkpoint {spec!r}; expected LABEL=RUN_DIR')
        if label in runs:
            raise ValueError(f'Duplicate checkpoint label {label!r}')
        runs[label] = Path(value)
    missing = sorted(set(RUN_LABELS) - set(runs))
    extra = sorted(set(runs) - set(RUN_LABELS))
    if missing or extra:
        raise ValueError(f'Checkpoint matrix must contain all 12 labels; missing={missing}, extra={extra}')
    return runs


def normalize_observation(observation, mean, variance, *, epsilon: float, clip_obs: float):
    """Return unclipped and SB3-compatible clipped normalized observations."""
    observation = np.asarray(observation, dtype=np.float64)
    mean, variance = np.asarray(mean), np.asarray(variance)
    if (observation.ndim == 0 or mean.ndim != 1 or mean.shape != variance.shape
            or observation.shape[-1:] != mean.shape):
        raise ValueError('Observation features and normalization arrays must have matching shapes')
    if not np.isfinite(observation).all() or not np.isfinite(mean).all() or not np.isfinite(variance).all():
        raise ValueError('Observation normalization inputs must be finite')
    if np.any(variance < 0) or not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError('Normalization variance and epsilon must be valid')
    if not np.isfinite(clip_obs) or clip_obs <= 0:
        raise ValueError('clip_obs must be positive and finite')
    unclipped = (observation - mean) / np.sqrt(variance + epsilon)
    return unclipped, np.clip(unclipped, -clip_obs, clip_obs).astype(np.float32)


def quaternion_clip_summary(values, clip_obs: float) -> dict:
    """Summarize pre-clip normalized quaternion components from policy rollouts."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 4:
        raise ValueError('Quaternion values must have shape (N, 4)')
    if not len(values) or not np.isfinite(values).all():
        raise ValueError('At least one finite quaternion observation is required')
    if not np.isfinite(clip_obs) or clip_obs <= 0:
        raise ValueError('clip_obs must be positive and finite')
    absolute = np.abs(values)
    return {
        'observations': len(values),
        'clip_obs': float(clip_obs),
        'component_abs_quantiles': {
            key: np.quantile(absolute, quantile, axis=0).tolist()
            for key, quantile in (('p50', .50), ('p95', .95), ('p99', .99))
        },
        'component_clip_fraction': np.mean(absolute >= clip_obs, axis=0).tolist(),
        'any_component_clip_fraction': float(np.mean(np.any(absolute >= clip_obs, axis=1))),
        'maximum_absolute_component': float(absolute.max()),
    }


def phase_action_disagreement(observations, actions, episode_ids, phases, mean, variance, *,
                              epsilon: float, clip_obs: float, seed: int = 0,
                              query_limit: int = 512, candidate_limit: int = 4096,
                              neighbors: int = 5, query_chunk: int = 32) -> dict:
    """Compare expert action disagreement among nearby observations across phases.

    Candidate and query subsampling bound memory for the full demonstration corpus. Neighbors
    from the same episode are excluded to avoid counting adjacent trajectory frames as
    independent evidence.
    """
    observations = np.asarray(observations, dtype=np.float32)
    actions = np.asarray(actions, dtype=np.float32)
    episode_ids = np.asarray(episode_ids)
    phases = np.asarray(phases)
    n = len(observations)
    if (observations.shape != (n, 51) or actions.shape != (n, 4)
            or episode_ids.shape != (n,) or phases.shape != (n,) or n < 2):
        raise ValueError('Demonstrations must have aligned (N,51), (N,4), (N,), and (N,) arrays')
    if (type(query_limit) is not int or query_limit <= 0
            or type(candidate_limit) is not int or candidate_limit <= 1
            or type(neighbors) is not int or neighbors <= 0
            or type(query_chunk) is not int or query_chunk <= 0):
        raise ValueError('Neighbor-analysis sample sizes must be positive integers')
    if not np.isfinite(observations).all() or not np.isfinite(actions).all():
        raise ValueError('Demonstrations contain nonfinite observations or actions')
    normalized, _ = normalize_observation(
        observations, mean, variance, epsilon=epsilon, clip_obs=clip_obs)
    rng = np.random.default_rng(seed)
    query_count = min(n, query_limit)
    candidate_count = min(n, candidate_limit)
    queries = rng.choice(n, size=query_count, replace=False)
    candidates = rng.choice(n, size=candidate_count, replace=False)
    same_action_rms, cross_action_rms = [], []
    same_distances, cross_distances = [], []
    k = min(neighbors, max(candidate_count - 1, 1))

    for start in range(0, len(queries), query_chunk):
        query_indices = queries[start:start + query_chunk]
        query_values = normalized[query_indices]
        candidate_values = normalized[candidates]
        delta = query_values[:, None, :] - candidate_values[None, :, :]
        distances = np.einsum('qcd,qcd->qc', delta, delta)
        same_episode = episode_ids[query_indices, None] == episode_ids[candidates][None, :]
        distances[same_episode] = np.inf
        nearest = np.argpartition(distances, kth=min(k - 1, candidate_count - 1), axis=1)[:, :k]
        nearest_distances = np.take_along_axis(distances, nearest, axis=1)
        order = np.argsort(nearest_distances, axis=1)
        nearest = np.take_along_axis(nearest, order, axis=1)
        nearest_distances = np.take_along_axis(nearest_distances, order, axis=1)
        for row, query_index in enumerate(query_indices):
            for column, candidate_column in enumerate(nearest[row]):
                candidate_index = candidates[candidate_column]
                if not np.isfinite(nearest_distances[row, column]):
                    continue
                delta_action = actions[candidate_index] - actions[query_index]
                action_rms = float(np.sqrt(np.mean(np.square(delta_action))))
                if phases[candidate_index] == phases[query_index]:
                    same_action_rms.append(action_rms)
                    same_distances.append(float(np.sqrt(nearest_distances[row, column])))
                else:
                    cross_action_rms.append(action_rms)
                    cross_distances.append(float(np.sqrt(nearest_distances[row, column])))

    def average(values):
        return float(np.mean(values)) if values else None

    same_mean, cross_mean = average(same_action_rms), average(cross_action_rms)
    return {
        'transitions': n,
        'queries_sampled': query_count,
        'candidates_sampled': candidate_count,
        'neighbors_requested': neighbors,
        'same_phase_neighbor_pairs': len(same_action_rms),
        'cross_phase_neighbor_pairs': len(cross_action_rms),
        'same_phase_action_rms': same_mean,
        'cross_phase_action_rms': cross_mean,
        'cross_to_same_action_rms_ratio': (
            cross_mean / same_mean if same_mean is not None and same_mean > 0
            and cross_mean is not None else None),
        'same_phase_neighbor_distance': average(same_distances),
        'cross_phase_neighbor_distance': average(cross_distances),
    }


def _terminal_predicates(info: dict, observation: np.ndarray, env_config) -> dict:
    from agents.common import OBS_LAYOUT

    status = info['stack']
    opening = float(observation[OBS_LAYOUT['gripper_opening']][0])
    gripper_open = bool(status['gripper_open'])
    robot_contact = bool(status['robot_contact'])
    linear_speed = float(status['linear_speed'])
    angular_speed = float(status['angular_speed'])
    return {
        'supported': bool(status['supported']),
        'gripper_open': bool(gripper_open),
        'released': bool(status['released']),
        'robot_contact': robot_contact,
        'xy_within_tolerance': bool(status['xy_error'] <= env_config.xy_tolerance),
        'z_within_tolerance': bool(status['z_error'] <= env_config.z_tolerance),
        'tilt_within_tolerance': bool(status['tilt_deg'] <= env_config.max_tilt_deg),
        'linear_speed_within_tolerance': bool(linear_speed <= env_config.max_linear_speed),
        'angular_speed_within_tolerance': bool(angular_speed <= env_config.max_angular_speed),
        'stable_now': bool(status['stable_now']),
        'opening': opening,
        'xy_error': float(status['xy_error']),
        'z_error': float(status['z_error']),
        'tilt_deg': float(status['tilt_deg']),
        'linear_speed': linear_speed,
        'angular_speed': angular_speed,
    }


def rollout_diagnostic(env: StackingEnv, act, pose, *, context_id: int, condition: str,
                       reset_seed: int, env_config, policy_label: str) -> tuple[dict, list]:
    """Run one deterministic episode and retain terminal success-condition evidence."""
    from agents.common import OBS_LAYOUT

    obs, _ = env.reset(seed=reset_seed, options={'movable_pose': pose})
    total_return = 0.0
    stage3_steps = 0
    first_stage3_step = None
    q_values = []
    terminated = truncated = False
    info = {}
    steps = 0
    while not (terminated or truncated):
        action, normalized_quaternion = act(obs)
        if normalized_quaternion is not None:
            q_values.append(np.asarray(normalized_quaternion, dtype=np.float64).copy())
        obs, reward, terminated, truncated, info = env.step(action)
        steps += 1
        total_return += float(reward)
        if info['stage'] == 3:
            stage3_steps += 1
            if first_stage3_step is None:
                first_stage3_step = steps
    if not info:
        raise RuntimeError('Environment returned no terminal information')
    predicates = _terminal_predicates(info, obs, env_config)
    requirements = (
        'supported', 'released', 'xy_within_tolerance', 'z_within_tolerance',
        'tilt_within_tolerance', 'linear_speed_within_tolerance',
        'angular_speed_within_tolerance',
    )
    blockers = [key for key in requirements if not predicates[key]]
    if not predicates['gripper_open']:
        blockers.append('gripper_open')
    if predicates['robot_contact']:
        blockers.append('robot_contact')
    record = {
        'policy': policy_label,
        'context_id': int(context_id),
        'condition': condition,
        'start_pose': np.asarray(pose, dtype=np.float64).tolist(),
        'movable_yaw_rad': float(2.0 * math.atan2(float(pose[6]), float(pose[3]))),
        'success': bool(info['is_success']),
        'steps': steps,
        'max_stage': int(info['ep_max_stage']),
        'stage3_steps': stage3_steps,
        'first_stage3_step': first_stage3_step,
        'timeout': bool(truncated),
        'failure': info.get('failure'),
        'return': total_return,
        'final_cube_height': float(obs[OBS_LAYOUT['cube_pos']][2]),
        'final_xy_error': predicates['xy_error'],
        'final_z_error': predicates['z_error'],
        'final_tilt_deg': predicates['tilt_deg'],
        'final_linear_speed': predicates['linear_speed'],
        'final_angular_speed': predicates['angular_speed'],
        'final_gripper_opening': predicates['opening'],
        'final_predicates': predicates,
        'blocking_conditions': blockers,
        'consecutive_stable_steps': int(info.get('consecutive_stable_steps', 0)),
        'required_stable_steps': int(info.get('required_stable_steps', 0)),
        'mean_reward_terms': {
            name: float(info[f'ep_mean_{name}'])
            for name in ('reach', 'grasp', 'lift', 'align', 'stable')
        },
        'quaternion_clip_fraction': (
            float(np.mean(np.abs(q_values) >= act.clip_obs))
            if q_values else None
        ),
    }
    return record, q_values


def _policy_summary(records: list[dict], condition: str) -> dict:
    selected = [record for record in records if record['condition'] == condition]
    successes = sum(record['success'] for record in selected)
    n = len(selected)
    stage3_failures = [record for record in selected
                       if not record['success'] and record['max_stage'] == 3]
    return {
        'episodes': n,
        'successes': successes,
        'success_rate': successes / n if n else None,
        'wilson95': wilson(successes, n),
        'max_stage_counts': {
            str(stage): sum(record['max_stage'] == stage for record in selected)
            for stage in range(5)
        },
        'stage3_failures': len(stage3_failures),
        'timeouts': sum(record['timeout'] for record in selected),
        'mean_steps': float(np.mean([record['steps'] for record in selected])) if n else None,
        'mean_final_xy_error': (
            float(np.mean([record['final_xy_error'] for record in selected])) if n else None
        ),
        'mean_final_z_error': (
            float(np.mean([record['final_z_error'] for record in selected])) if n else None
        ),
        'mean_stage3_failure_blockers': {
            key: float(np.mean([
                (record['final_predicates'][key] if key == 'robot_contact'
                 else not record['final_predicates'][key])
                for record in stage3_failures
            ])) if stage3_failures else None
            for key in ('supported', 'gripper_open', 'released', 'robot_contact',
                        'xy_within_tolerance', 'z_within_tolerance',
                        'tilt_within_tolerance', 'linear_speed_within_tolerance',
                        'angular_speed_within_tolerance')
        },
    }


def _paired_outcomes(first: list[dict], second: list[dict]) -> dict:
    first_by_context = {record['context_id']: record['success'] for record in first}
    second_by_context = {record['context_id']: record['success'] for record in second}
    if len(first_by_context) != len(first) or len(second_by_context) != len(second):
        raise ValueError('Paired comparisons cannot contain duplicate contexts')
    if not first_by_context:
        raise ValueError('Paired comparisons need at least one context')
    if first_by_context.keys() != second_by_context.keys():
        raise ValueError('Paired comparisons must use exactly the same contexts')
    only_first = sum(first_by_context[key] and not second_by_context[key]
                     for key in first_by_context)
    only_second = sum(second_by_context[key] and not first_by_context[key]
                      for key in first_by_context)
    n = len(first_by_context)
    successes_first = sum(first_by_context.values())
    successes_second = sum(second_by_context.values())
    return {
        'episodes': n,
        'first_successes': successes_first,
        'first_wilson95': wilson(successes_first, n),
        'second_successes': successes_second,
        'second_wilson95': wilson(successes_second, n),
        'only_first': only_first,
        'only_second': only_second,
        'exact_mcnemar_p': exact_mcnemar(only_first, only_second),
    }


def _load_run(label: str, run_dir: Path) -> dict:
    from agents.common import load_config, make_stack_config
    from agents.train_ppo import repo_path

    run_dir = repo_path(run_dir)
    config_path = run_dir / 'config.yaml'
    metadata_path = run_dir / 'metadata.json'
    for artifact in (config_path, metadata_path, run_dir / 'final_model.zip',
                     run_dir / 'vecnormalize.pkl'):
        if not artifact.is_file():
            raise FileNotFoundError(f'{label}: required artifact is missing: {artifact}')
    config = load_config(config_path)
    metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
    match = LABEL_RE.fullmatch(label)
    if match is None:
        raise ValueError(f'Invalid checkpoint label {label!r}')
    arm, kind, seed = match.group(1), match.group(2), int(match.group(3))
    expected_method = 'behavior_cloning' if kind == 'bc' else 'ppo_from_bc'
    if metadata.get('method') != expected_method or metadata.get('seed') != seed:
        raise ValueError(f'{label}: checkpoint metadata method/seed does not match its label')
    cfg = make_stack_config(config['env'])
    expected_yaw = YAW_HALF_RANGE if arm == 'yaw' else 0.0
    if not np.isclose(cfg.spawn_yaw_jitter, expected_yaw, atol=1e-9):
        raise ValueError(f'{label}: configured yaw range does not match the label')
    if not config['normalize'].get('norm_obs') or config['normalize'].get('norm_reward'):
        raise ValueError(f'{label}: expected frozen observation-only normalization')
    if not isinstance(metadata.get('dataset'), str) or not metadata['dataset']:
        raise ValueError(f'{label}: demonstration dataset provenance is missing')
    return {
        'label': label,
        'run_dir': run_dir,
        'config': config,
        'metadata': metadata,
        'env_config': cfg,
        'arm': arm,
        'kind': kind,
        'seed': seed,
    }


def _load_demo_dataset(run: dict) -> dict:
    from agents.train_ppo import repo_path

    dataset_dir = repo_path(run['metadata']['dataset'])
    arrays_path = dataset_dir / 'demonstrations.npz'
    if not arrays_path.is_file():
        raise FileNotFoundError(f'{run["label"]}: missing demonstration archive {arrays_path}')
    with np.load(arrays_path, allow_pickle=False) as arrays:
        required = ('observations', 'actions', 'episode_ids', 'phases')
        if any(name not in arrays.files for name in required):
            raise ValueError(f'{arrays_path} is missing one of {required}')
        data = {name: arrays[name].copy() for name in required}
    n = len(data['observations'])
    if (data['observations'].shape != (n, 51) or data['actions'].shape != (n, 4)
            or data['episode_ids'].shape != (n,) or data['phases'].shape != (n,)):
        raise ValueError(f'{arrays_path} contains misaligned demonstration arrays')
    return data


def _load_normalizer(run: dict, env_config):
    import torch
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from agents.common import make_env_fn

    torch.set_num_threads(1)
    vec = VecNormalize.load(
        str(run['run_dir'] / 'vecnormalize.pkl'),
        DummyVecEnv([make_env_fn(env_config)]),
    )
    normalize_config = run['config']['normalize']
    if not vec.norm_obs or vec.norm_reward:
        vec.close()
        raise ValueError(f'{run["label"]}: saved normalizer must use observation-only normalization')
    if not np.isclose(vec.clip_obs, normalize_config['clip_obs'], atol=1e-8):
        vec.close()
        raise ValueError(f'{run["label"]}: saved normalizer clip_obs differs from config')
    if (vec.obs_rms.mean.shape != (51,) or vec.obs_rms.var.shape != (51,)
            or not np.isfinite(vec.obs_rms.mean).all()
            or not np.isfinite(vec.obs_rms.var).all()
            or np.any(vec.obs_rms.var < 0)):
        vec.close()
        raise ValueError(f'{run["label"]}: saved observation statistics are invalid')
    vec.training = False
    return vec


def _run_actor(env: StackingEnv, run: dict, eval_config, pairs: list[dict]) -> dict:
    import torch
    from agents.common import OBS_LAYOUT

    quaternion_slice = OBS_LAYOUT['cube_quat']

    torch.set_num_threads(1)
    normalizer = _load_normalizer(run, eval_config)
    all_q_values = []
    records = []
    policy = None
    try:
        if normalizer.training:
            raise RuntimeError(f'{run["label"]}: observation normalizer must be frozen for inference')
        policy = load_sb3_policy_for_inference(
            run['run_dir'] / 'final_model.zip', device='cpu')
        mean = np.asarray(normalizer.obs_rms.mean, dtype=np.float64).copy()
        variance = np.asarray(normalizer.obs_rms.var, dtype=np.float64).copy()
        count = float(normalizer.obs_rms.count)
        epsilon = float(normalizer.epsilon)
        clip_obs = float(normalizer.clip_obs)

        def actor(obs):
            raw, clipped = normalize_observation(
                obs, mean, variance, epsilon=epsilon, clip_obs=clip_obs)
            normalized = normalizer.normalize_obs(obs)
            if not np.allclose(normalized, clipped, atol=2e-5, rtol=2e-5):
                raise RuntimeError('Local normalization calculation differs from VecNormalize')
            q_values = raw[quaternion_slice].copy()
            action, _ = policy.predict(normalized, deterministic=True)
            return np.asarray(action, dtype=np.float32).reshape(-1), q_values

        actor.clip_obs = clip_obs
        for pair in pairs:
            for condition, pose in (('zero_yaw', pair['zero_yaw_pose']),
                                    ('random_yaw', pair['random_yaw_pose'])):
                reset_seed = CONTEXT_SEED + pair['context_id']
                record, q_values = rollout_diagnostic(
                    env, actor, pose, context_id=pair['context_id'], condition=condition,
                    reset_seed=reset_seed, env_config=eval_config, policy_label=run['label'])
                records.append(record)
                all_q_values.extend(q_values)
        observation_count = float(normalizer.obs_rms.count)
        if (normalizer.training
                or not np.array_equal(normalizer.obs_rms.mean, mean)
                or not np.array_equal(normalizer.obs_rms.var, variance)
                or float(normalizer.obs_rms.count) != count):
            raise RuntimeError(f'{run["label"]}: observation statistics changed during inference')
    finally:
        normalizer.close()
        if policy is not None:
            del policy

    q_matrix = np.asarray(all_q_values, dtype=np.float64)
    q_summary = quaternion_clip_summary(q_matrix, clip_obs)
    failed = [record['quaternion_clip_fraction'] for record in records
              if not record['success'] and record['quaternion_clip_fraction'] is not None]
    succeeded = [record['quaternion_clip_fraction'] for record in records
                 if record['success'] and record['quaternion_clip_fraction'] is not None]
    q_summary['failed_episode_mean_clip_fraction'] = float(np.mean(failed)) if failed else None
    q_summary['successful_episode_mean_clip_fraction'] = (
        float(np.mean(succeeded)) if succeeded else None
    )
    q_summary['failed_episode_any_clip_rate'] = (
        float(np.mean([value > 0 for value in failed])) if failed else None
    )
    q_summary['successful_episode_any_clip_rate'] = (
        float(np.mean([value > 0 for value in succeeded])) if succeeded else None
    )
    return {'records': records, 'normalization': {
        'observation_count': observation_count,
        'quaternion_mean': mean[quaternion_slice].tolist(),
        'quaternion_std': np.sqrt(variance[quaternion_slice]).tolist(),
        'quaternion_preclip': q_summary,
    }}


def smoke_evaluate(eval_set_path: Path, output_dir: Path, run_specs: list[str],
                   *, expected_sha256: str) -> dict:
    """Evaluate BC and PPO checkpoints on one matched pair to exercise inference."""
    from agents.common import StackingEnv, write_json
    from agents.train_ppo import repo_path

    eval_set_path, output_dir = repo_path(eval_set_path), repo_path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f'Smoke output directory already exists: {output_dir}')
    actual_sha256 = hashlib.sha256(eval_set_path.read_bytes()).hexdigest()
    if actual_sha256.lower() != expected_sha256.lower():
        raise ValueError(
            f'Evaluation pose-set hash mismatch: expected {expected_sha256}, got {actual_sha256}')
    if not run_specs:
        raise ValueError('Smoke evaluation requires at least one checkpoint')
    runs = {}
    base_config = None
    for run_spec in run_specs:
        label, separator, run_dir = run_spec.partition('=')
        if not separator or not run_dir or not LABEL_RE.fullmatch(label):
            raise ValueError('Smoke checkpoints must use LABEL=RUN_DIR for known diagnostic labels')
        if label in runs:
            raise ValueError(f'Duplicate smoke checkpoint label {label!r}')
        run = _load_run(label, Path(run_dir))
        candidate_config = dataclasses.replace(run['env_config'], spawn_yaw_jitter=0.0)
        if base_config is None:
            base_config = candidate_config
        elif candidate_config != base_config:
            raise ValueError('Smoke checkpoints must use matched environment configurations')
        runs[label] = run
    if {run['kind'] for run in runs.values()} != {'bc', 'ppo'}:
        raise ValueError('Smoke evaluation must include both BC and PPO checkpoints')

    data = json.loads(eval_set_path.read_text(encoding='utf-8'))
    validate_paired_pose_set(data, runs[next(iter(runs))]['env_config'],
                             expected_count=N_CONTEXTS)
    env = StackingEnv(config=base_config)
    results = {}
    try:
        for label, run in runs.items():
            result = _run_actor(env, run, base_config, data['pairs'][:1])
            records = result['records']
            if (len(records) != 2
                    or {row['condition'] for row in records} != {'zero_yaw', 'random_yaw'}):
                raise RuntimeError(
                    f'Smoke evaluation for {label} did not produce both matched episodes')
            results[label] = result
    finally:
        env.close()

    output_dir.mkdir(parents=True, exist_ok=False)
    policy_summaries = {}
    for label, result in results.items():
        run = runs[label]
        policy_path = output_dir / f'{label}.json'
        write_json(policy_path, {
            'run_dir': str(run['run_dir']),
            'checkpoint': str(run['run_dir'] / 'final_model.zip'),
            'normalization': str(run['run_dir'] / 'vecnormalize.pkl'),
            'eval_set': str(eval_set_path),
            'eval_set_sha256': actual_sha256,
            'episodes': result['records'],
            'normalization_diagnostics': result['normalization'],
        })
        policy_summaries[label] = {
            'episodes_run': len(result['records']),
            'successes': sum(row['success'] for row in result['records']),
            'normalization_diagnostics': result['normalization'],
            'policy_output': str(policy_path),
        }
    summary = {
        'smoke_test': True,
        'policies': policy_summaries,
        'episodes_run': sum(row['episodes_run'] for row in policy_summaries.values()),
        'successes': sum(row['successes'] for row in policy_summaries.values()),
        'eval_set_sha256': actual_sha256,
    }
    write_json(output_dir / 'summary.json', summary)
    summary = validate_smoke_output(
        output_dir, runs, expected_sha256=actual_sha256, eval_set_path=eval_set_path)
    print(f'SMOKE_SUMMARY={output_dir / "summary.json"} '
          f'EPISODES={summary["episodes_run"]}', flush=True)
    return summary


def _run_expert(env: StackingEnv, env_config, pairs: list[dict]) -> list[dict]:
    from environments.scripted_policy import ScriptedStackPolicy

    records = []
    for pair in pairs:
        for condition, pose in (('zero_yaw', pair['zero_yaw_pose']),
                                ('random_yaw', pair['random_yaw_pose'])):
            reset_seed = CONTEXT_SEED + pair['context_id']
            policy = ScriptedStackPolicy(env_config)
            record, _ = rollout_diagnostic(
                env, lambda obs, p=policy: (p.act(obs), None), pose,
                context_id=pair['context_id'], condition=condition, reset_seed=reset_seed,
                env_config=env_config, policy_label='scripted_expert')
            records.append(record)
    return records


def _write_policy_result(output_dir: Path, label: str, payload: dict) -> None:
    from agents.common import write_json

    write_json(output_dir / f'{label}.json', payload)


def _read_output_json(path: Path) -> dict:
    def reject_constant(value):
        raise ValueError(f'{path} contains non-standard JSON number {value}')

    payload = json.loads(path.read_text(encoding='utf-8'), parse_constant=reject_constant)
    if not isinstance(payload, dict):
        raise ValueError(f'{path} must contain a JSON object')

    def check_finite(value, location):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f'{path} contains a non-finite number at {location}')
        if isinstance(value, dict):
            for key, child in value.items():
                check_finite(child, f'{location}.{key}')
        elif isinstance(value, list):
            for index, child in enumerate(value):
                check_finite(child, f'{location}[{index}]')

    check_finite(payload, '$')
    return payload


def _validate_episode_records(records, *, label: str, expected_contexts: int) -> None:
    if not isinstance(records, list) or len(records) != 2 * expected_contexts:
        raise ValueError(
            f'{label}: expected {2 * expected_contexts} episode records, '
            f'found {len(records) if isinstance(records, list) else "non-list"}')
    found = {condition: set() for condition in ('zero_yaw', 'random_yaw')}
    for record in records:
        if (not isinstance(record, dict) or record.get('policy') != label
                or record.get('condition') not in found
                or type(record.get('context_id')) is not int
                or type(record.get('success')) is not bool):
            raise ValueError(f'{label}: malformed episode record')
        condition = record['condition']
        context_id = record['context_id']
        if not 0 <= context_id < expected_contexts or context_id in found[condition]:
            raise ValueError(f'{label}: duplicate or out-of-range {condition} context')
        found[condition].add(context_id)
    expected_ids = set(range(expected_contexts))
    if any(contexts != expected_ids for contexts in found.values()):
        raise ValueError(f'{label}: episode records are not a complete matched pose set')


def validate_smoke_output(output_dir: Path, runs: dict, *, expected_sha256: str,
                          eval_set_path: Path | None = None) -> dict:
    """Validate the serialized smoke files before reporting success."""
    summary = _read_output_json(output_dir / 'summary.json')
    labels = set(runs)
    policies = summary.get('policies')
    if (summary.get('smoke_test') is not True
            or summary.get('eval_set_sha256') != expected_sha256
            or not isinstance(policies, dict)
            or set(policies) != labels
            or summary.get('episodes_run') != 2 * len(labels)):
        raise ValueError('Smoke summary metadata, policy set, or episode count is invalid')

    total_successes = 0
    for label, run in runs.items():
        policy_path = output_dir / f'{label}.json'
        policy = _read_output_json(policy_path)
        if (policy.get('eval_set_sha256') != expected_sha256
                or (eval_set_path is not None
                    and Path(policy.get('eval_set', '')).resolve() != eval_set_path.resolve())
                or Path(policy.get('checkpoint', '')).resolve()
                != (run['run_dir'] / 'final_model.zip').resolve()
                or Path(policy.get('normalization', '')).resolve()
                != (run['run_dir'] / 'vecnormalize.pkl').resolve()):
            raise ValueError(f'{label}: serialized checkpoint or pose-set provenance is invalid')
        records = policy.get('episodes')
        _validate_episode_records(records, label=label, expected_contexts=1)
        normalization = policy.get('normalization_diagnostics')
        if not isinstance(normalization, dict):
            raise ValueError(f'{label}: normalization diagnostics are missing')
        count = normalization.get('observation_count')
        if (not isinstance(count, (int, float)) or isinstance(count, bool)
                or not math.isfinite(count) or count <= 0):
            raise ValueError(f'{label}: invalid frozen-normalizer observation count')
        for key in ('quaternion_mean', 'quaternion_std'):
            values = normalization.get(key)
            if (not isinstance(values, list) or len(values) != 4
                    or any(not isinstance(value, (int, float)) or isinstance(value, bool)
                           or not math.isfinite(value) for value in values)):
                raise ValueError(f'{label}: {key} must contain four finite values')
        if not isinstance(normalization.get('quaternion_preclip'), dict):
            raise ValueError(f'{label}: quaternion clipping diagnostics are missing')

        policy_summary = policies[label]
        successes = sum(record['success'] for record in records)
        if (not isinstance(policy_summary, dict)
                or policy_summary.get('episodes_run') != 2
                or policy_summary.get('successes') != successes
                or policy_summary.get('normalization_diagnostics') != normalization
                or Path(policy_summary.get('policy_output', '')).resolve()
                != policy_path.resolve()):
            raise ValueError(f'{label}: summary does not match its serialized policy output')
        total_successes += successes
    if summary.get('successes') != total_successes:
        raise ValueError('Smoke summary success count does not match episode records')
    return summary


def validate_diagnostic_output(output_dir: Path, *, eval_hash: str, runs: dict,
                               eval_set_path: Path,
                               expected_contexts: int = N_CONTEXTS) -> dict:
    """Validate all per-policy files and the final diagnostic summary."""
    labels = (*RUN_LABELS, 'scripted_expert')
    records_by_label = {}
    payloads_by_label = {}
    for label in labels:
        payload = _read_output_json(output_dir / f'{label}.json')
        if (payload.get('eval_set_sha256') != eval_hash
                or Path(payload.get('eval_set', '')).resolve() != eval_set_path.resolve()):
            raise ValueError(f'{label}: output evaluation-set hash mismatch')
        if label != 'scripted_expert':
            run = runs[label]
            if (Path(payload.get('checkpoint', '')).resolve()
                    != (run['run_dir'] / 'final_model.zip').resolve()
                    or Path(payload.get('normalization', '')).resolve()
                    != (run['run_dir'] / 'vecnormalize.pkl').resolve()):
                raise ValueError(f'{label}: output checkpoint provenance is invalid')
        records = payload.get('episodes')
        _validate_episode_records(records, label=label, expected_contexts=expected_contexts)
        records_by_label[label] = records
        payloads_by_label[label] = payload

    summary = _read_output_json(output_dir / 'summary.json')
    if (summary.get('eval_set_sha256') != eval_hash
            or Path(summary.get('eval_set', '')).resolve() != eval_set_path.resolve()
            or summary.get('contexts') != expected_contexts
            or summary.get('poses_per_policy') != 2 * expected_contexts
            or summary.get('checkpoint') != 'final'
            or not isinstance(summary.get('runs'), dict)
            or set(summary['runs']) != set(labels)
            or not isinstance(summary.get('normalization'), dict)
            or set(summary['normalization']) != set(RUN_LABELS)
            or not isinstance(summary.get('demonstration_action_disagreement'), dict)
            or set(summary['demonstration_action_disagreement']) != {'yaw', 'zero'}
            or not isinstance(summary.get('paired'), dict)
            or not summary['paired']):
        raise ValueError('Final diagnostic summary metadata or policy set is invalid')
    for label, records in records_by_label.items():
        for condition in ('zero_yaw', 'random_yaw'):
            selected = [record for record in records if record['condition'] == condition]
            row = summary['runs'][label].get(condition)
            if (not isinstance(row, dict)
                    or row.get('episodes') != expected_contexts
                    or row.get('successes') != sum(record['success'] for record in selected)):
                raise ValueError(f'{label}: summary does not match {condition} episode records')
        if label != 'scripted_expert':
            payload = payloads_by_label[label]
            if payload.get('normalization_diagnostics') != summary['normalization'].get(label):
                raise ValueError(f'{label}: summary normalization differs from policy output')
    return summary


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_run_matrix(loaded_runs: dict[str, dict]) -> tuple[dict, object]:
    from agents.common import load_config, make_stack_config
    from agents.train_ppo import repo_path

    reference = loaded_runs['yaw_bc_s0']
    base_config = dataclasses.replace(reference['env_config'], spawn_yaw_jitter=0.0)
    for label, run in loaded_runs.items():
        if dataclasses.replace(run['env_config'], spawn_yaw_jitter=0.0) != base_config:
            raise ValueError(f'{label}: environment differs beyond the declared yaw randomization')
        if run['config']['normalize'] != reference['config']['normalize']:
            raise ValueError(f'{label}: observation normalization config differs from the control')

    for arm in ('yaw', 'zero'):
        bc = loaded_runs[f'{arm}_bc_s0']
        dataset = repo_path(bc['metadata']['dataset'])
        dataset_config = load_config(dataset / 'config.yaml')
        dataset_metadata = json.loads((dataset / 'metadata.json').read_text(encoding='utf-8'))
        if make_stack_config(dataset_config['env']) != bc['env_config']:
            raise ValueError(f'{arm}: demonstration config differs from BC checkpoint config')
        if make_stack_config(dataset_metadata['env_config']) != bc['env_config']:
            raise ValueError(f'{arm}: demonstration metadata environment differs from its checkpoints')
        expected_demo_hash = bc['metadata'].get('dataset_sha256', {}).get('demonstrations.npz')
        if not expected_demo_hash or _sha256_file(dataset / 'demonstrations.npz') != expected_demo_hash:
            raise ValueError(f'{arm}: demonstration archive does not match checkpoint provenance')
        for seed in range(3):
            bc_run = loaded_runs[f'{arm}_bc_s{seed}']
            ppo_run = loaded_runs[f'{arm}_ppo_s{seed}']
            if repo_path(bc_run['metadata']['dataset']) != dataset:
                raise ValueError(f'{bc_run["label"]}: demonstration dataset differs within BC seeds')
            bc_hash = bc_run['metadata'].get('dataset_sha256', {}).get('demonstrations.npz')
            if bc_hash != expected_demo_hash:
                raise ValueError(f'{bc_run["label"]}: dataset hash differs within BC seeds')
            if repo_path(ppo_run['metadata']['dataset']) != dataset:
                raise ValueError(f'{ppo_run["label"]}: dataset differs from its BC initialization')
            if repo_path(ppo_run['metadata'].get('source_run', '')) != bc_run['run_dir']:
                raise ValueError(f'{ppo_run["label"]}: source BC run does not match its seed')
            source_hashes = ppo_run['metadata'].get('source_sha256', {})
            for name in ('final_model.zip', 'vecnormalize.pkl', 'config.yaml'):
                expected_hash = source_hashes.get(name)
                if not expected_hash or _sha256_file(bc_run['run_dir'] / name) != expected_hash:
                    raise ValueError(f'{ppo_run["label"]}: source BC artifact hash mismatch for {name}')
    return reference, base_config


def preflight_diagnostic(eval_set_path: Path, run_specs: list[str]) -> dict:
    """Verify all saved inputs and normalizers without evaluating or training."""
    from agents.train_ppo import repo_path

    runs = parse_run_specs(run_specs)
    eval_set_path = repo_path(eval_set_path)
    if not eval_set_path.is_file():
        raise FileNotFoundError(f'Diagnostic pose set is missing: {eval_set_path}')
    data = json.loads(eval_set_path.read_text(encoding='utf-8'))
    loaded_runs = {label: _load_run(label, path) for label, path in runs.items()}
    reference, base_config = _validate_run_matrix(loaded_runs)
    validate_paired_pose_set(data, reference['env_config'], expected_count=N_CONTEXTS)

    datasets = {}
    for label, run in loaded_runs.items():
        dataset = repo_path(run['metadata']['dataset'])
        for name in ('demonstrations.npz', 'metadata.json', 'config.yaml'):
            artifact = dataset / name
            if not artifact.is_file() or artifact.stat().st_size == 0:
                raise FileNotFoundError(f'{label}: required dataset artifact is missing or empty: {artifact}')
        datasets[str(dataset)] = dataset
    for arm in ('yaw', 'zero'):
        demo = _load_demo_dataset(loaded_runs[f'{arm}_bc_s0'])
        if not np.isfinite(demo['observations']).all() or not np.isfinite(demo['actions']).all():
            raise ValueError(f'{arm}: demonstration arrays contain nonfinite values')

    normalizer_checks = {}
    for label in RUN_LABELS:
        run = loaded_runs[label]
        model_path = run['run_dir'] / 'final_model.zip'
        if model_path.stat().st_size == 0:
            raise FileNotFoundError(f'{label}: checkpoint is empty: {model_path}')
        try:
            with zipfile.ZipFile(model_path) as archive:
                corrupt_member = archive.testzip()
        except zipfile.BadZipFile as error:
            raise ValueError(f'{label}: checkpoint is not a valid ZIP archive') from error
        if corrupt_member is not None:
            raise ValueError(f'{label}: checkpoint member is corrupt: {corrupt_member}')
        normalizer = _load_normalizer(run, base_config)
        try:
            normalizer_checks[label] = {
                'path': str(run['run_dir'] / 'vecnormalize.pkl'),
                'observation_count': float(normalizer.obs_rms.count),
                'clip_obs': float(normalizer.clip_obs),
                'training': bool(normalizer.training),
                'norm_obs': bool(normalizer.norm_obs),
                'norm_reward': bool(normalizer.norm_reward),
            }
        finally:
            normalizer.close()

    return {
        'eval_set': str(eval_set_path),
        'contexts': len(data['pairs']),
        'checkpoints': {
            label: {
                'run_dir': str(loaded_runs[label]['run_dir']),
                'dataset': loaded_runs[label]['metadata']['dataset'],
            }
            for label in RUN_LABELS
        },
        'unique_datasets': sorted(datasets),
        'normalizers': normalizer_checks,
        'training_started': False,
        'episodes_run': 0,
    }


def _summarize_results(policy_records: dict[str, list[dict]], expert_records: list[dict],
                       normalization: dict, demo_diagnostics: dict, *, eval_hash: str) -> dict:
    all_records = dict(policy_records)
    all_records['scripted_expert'] = expert_records
    summary = {
        'eval_set_sha256': eval_hash,
        'contexts': N_CONTEXTS,
        'poses_per_policy': 2 * N_CONTEXTS,
        'checkpoint': 'final',
        'runs': {},
        'normalization': normalization,
        'demonstration_action_disagreement': demo_diagnostics,
        'paired': {},
    }
    for label, records in all_records.items():
        summary['runs'][label] = {
            condition: _policy_summary(records, condition)
            for condition in ('zero_yaw', 'random_yaw')
        }

    for label, records in all_records.items():
        summary['paired'][f'{label}__random_yaw_vs_zero_yaw'] = _paired_outcomes(
            [row for row in records if row['condition'] == 'random_yaw'],
            [row for row in records if row['condition'] == 'zero_yaw'],
        )

    for arm in ('yaw', 'zero'):
        for kind in ('bc', 'ppo'):
            for seed in range(3):
                label = f'{arm}_{kind}_s{seed}'
                other_arm = f'{"zero" if arm == "yaw" else "yaw"}_{kind}_s{seed}'
                for condition in ('zero_yaw', 'random_yaw'):
                    first = [row for row in policy_records[label] if row['condition'] == condition]
                    second = [row for row in policy_records[other_arm] if row['condition'] == condition]
                    summary['paired'][f'{label}__vs__{other_arm}__{condition}'] = (
                        _paired_outcomes(first, second)
                    )
        for seed in range(3):
            for condition in ('zero_yaw', 'random_yaw'):
                bc = [row for row in policy_records[f'{arm}_bc_s{seed}']
                      if row['condition'] == condition]
                ppo = [row for row in policy_records[f'{arm}_ppo_s{seed}']
                       if row['condition'] == condition]
                summary['paired'][f'{arm}_bc_s{seed}__vs__{arm}_ppo_s{seed}__{condition}'] = (
                    _paired_outcomes(bc, ppo)
                )

    ppo_degradation_seeds = []
    for seed in range(3):
        key = f'yaw_bc_s{seed}__vs__yaw_ppo_s{seed}__random_yaw'
        comparison = summary['paired'][key]
        bc_rate = comparison['first_successes'] / comparison['episodes']
        ppo_rate = comparison['second_successes'] / comparison['episodes']
        if bc_rate - ppo_rate >= 0.20 and comparison['exact_mcnemar_p'] < 0.05:
            ppo_degradation_seeds.append(seed)

    expert_yaw = summary['paired']['scripted_expert__random_yaw_vs_zero_yaw']
    expert_drop = (expert_yaw['second_successes'] - expert_yaw['first_successes']) / expert_yaw['episodes']
    failed_clip = [
        row['quaternion_clip_fraction']
        for label, rows in policy_records.items()
        if label.startswith('yaw_ppo_')
        for row in rows
        if row['condition'] == 'random_yaw' and not row['success']
    ]
    success_clip = [
        row['quaternion_clip_fraction']
        for label, rows in policy_records.items()
        if label.startswith('yaw_ppo_')
        for row in rows
        if row['condition'] == 'random_yaw' and row['success']
    ]
    failed_clip_mean = float(np.mean(failed_clip)) if failed_clip else None
    success_clip_mean = float(np.mean(success_clip)) if success_clip else None
    failed_any_clip = float(np.mean([value > 0 for value in failed_clip])) if failed_clip else None
    success_any_clip = float(np.mean([value > 0 for value in success_clip])) if success_clip else None
    yaw_demo = demo_diagnostics['yaw']
    zero_demo = demo_diagnostics['zero']
    yaw_excess = max(
        0.0,
        (yaw_demo['cross_phase_action_rms'] or 0.0)
        - (yaw_demo['same_phase_action_rms'] or 0.0),
    )
    zero_excess = max(
        0.0,
        (zero_demo['cross_phase_action_rms'] or 0.0)
        - (zero_demo['same_phase_action_rms'] or 0.0),
    )
    clipping_comparable = failed_any_clip is not None and success_any_clip is not None
    normalization_warning = (
        failed_clip_mean is not None and failed_clip_mean > 0.05
        and clipping_comparable
        and failed_any_clip >= 2.0 * max(success_any_clip, 1e-12)
    )
    summary['predeclared_flags'] = {
        'ppo_degradation_supported_seed_count': len(ppo_degradation_seeds),
        'ppo_degradation_supporting_seeds': ppo_degradation_seeds,
        'expert_yaw_success_drop': expert_drop,
        'expert_yaw_drop_supported': (
            expert_drop >= 0.10 and expert_yaw['exact_mcnemar_p'] < 0.05
        ),
        'yaw_ppo_failed_episode_mean_quaternion_clip_fraction': failed_clip_mean,
        'yaw_ppo_successful_episode_mean_quaternion_clip_fraction': success_clip_mean,
        'yaw_ppo_failed_episode_any_clip_rate': failed_any_clip,
        'yaw_ppo_successful_episode_any_clip_rate': success_any_clip,
        'normalization_warning': normalization_warning if clipping_comparable else None,
        'yaw_cross_phase_action_excess': yaw_excess,
        'zero_cross_phase_action_excess': zero_excess,
        'phase_ambiguity_screening_flag': (
            (yaw_demo['cross_to_same_action_rms_ratio'] or 0.0) > 2.0
            and yaw_excess > 2.0 * max(zero_excess, 1e-12)
        ),
    }
    return summary


def evaluate_diagnostic(eval_set_path: Path, output_dir: Path,
                        run_specs: list[str]) -> dict:
    """Evaluate every checkpoint and the expert in one batched invocation."""
    from agents.common import StackingEnv, write_json
    from agents.train_ppo import repo_path

    runs = parse_run_specs(run_specs)
    eval_set_path, output_dir = repo_path(eval_set_path), repo_path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f'Output directory already exists: {output_dir}')
    data = json.loads(eval_set_path.read_text(encoding='utf-8'))
    loaded_runs = {label: _load_run(label, path) for label, path in runs.items()}
    reference, base_config = _validate_run_matrix(loaded_runs)
    validate_paired_pose_set(data, reference['env_config'], expected_count=N_CONTEXTS)

    demos = {}
    for arm in ('yaw', 'zero'):
        demos[arm] = _load_demo_dataset(loaded_runs[f'{arm}_bc_s0'])
    output_dir.mkdir(parents=True, exist_ok=False)
    eval_hash = hashlib.sha256(eval_set_path.read_bytes()).hexdigest()
    env = StackingEnv(config=base_config)
    policy_records = {}
    normalizations = {}
    demo_diagnostics = {}
    try:
        for label in RUN_LABELS:
            run = loaded_runs[label]
            print(f'=== {label}: {2 * N_CONTEXTS} episodes', flush=True)
            result = _run_actor(env, run, base_config, data['pairs'])
            policy_records[label] = result['records']
            normalizations[label] = result['normalization']
            _write_policy_result(output_dir, label, {
                'run_dir': str(run['run_dir']),
                'checkpoint': str(run['run_dir'] / 'final_model.zip'),
                'normalization': str(run['run_dir'] / 'vecnormalize.pkl'),
                'eval_set': str(eval_set_path),
                'eval_set_sha256': eval_hash,
                'episodes': result['records'],
                'normalization_diagnostics': result['normalization'],
            })

        print(f'=== scripted_expert: {2 * len(data["pairs"])} episodes', flush=True)
        expert_records = _run_expert(env, base_config, data['pairs'])
        _write_policy_result(output_dir, 'scripted_expert', {
            'eval_set': str(eval_set_path),
            'eval_set_sha256': eval_hash,
            'episodes': expert_records,
        })
        for arm in ('yaw', 'zero'):
            run = loaded_runs[f'{arm}_bc_s0']
            normalizer = _load_normalizer(run, base_config)
            try:
                demo = demos[arm]
                demo_diagnostics[arm] = phase_action_disagreement(
                    demo['observations'], demo['actions'], demo['episode_ids'], demo['phases'],
                    normalizer.obs_rms.mean, normalizer.obs_rms.var,
                    epsilon=float(normalizer.epsilon), clip_obs=float(normalizer.clip_obs),
                )
            finally:
                normalizer.close()
    finally:
        env.close()

    summary = _summarize_results(
        policy_records, expert_records, normalizations, demo_diagnostics, eval_hash=eval_hash)
    summary['eval_set'] = str(eval_set_path)
    summary['output_dir'] = str(output_dir)
    write_json(output_dir / 'summary.json', summary)
    summary = validate_diagnostic_output(
        output_dir,
        eval_hash=eval_hash,
        runs=loaded_runs,
        eval_set_path=eval_set_path,
        expected_contexts=len(data['pairs']),
    )
    print(f'SUMMARY={output_dir / "summary.json"}', flush=True)
    return summary


def _prepare(args) -> int:
    from agents.common import load_config, write_json
    from agents.train_ppo import repo_path

    config = load_config(args.config)
    payload = build_paired_pose_set(config)
    output = repo_path(args.output)
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite fixed evaluation data: {output}')
    write_json(output, payload)
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    print(f'POSE_SET={output} PAIRS={len(payload["pairs"])} SHA256={digest}', flush=True)
    return 0


def _evaluate(args) -> int:
    evaluate_diagnostic(args.eval_set, args.output_dir, args.runs)
    return 0


def _preflight(args) -> int:
    report = preflight_diagnostic(args.eval_set, args.runs)
    print(json.dumps(report, indent=2))
    print('PREFLIGHT_OK CHECKPOINTS=12 EPISODES_RUN=0 TRAINING_STARTED=False', flush=True)
    return 0


def _smoke(args) -> int:
    smoke_evaluate(
        args.eval_set,
        args.output_dir,
        args.run,
        expected_sha256=args.expected_sha256,
    )
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest='command', required=True)
    prepare = subparsers.add_parser('prepare', help='generate the fresh matched pose set')
    prepare.add_argument('--config', type=Path, required=True)
    prepare.add_argument('--output', type=Path, required=True)
    prepare.set_defaults(func=_prepare)

    evaluate = subparsers.add_parser('evaluate', help='score all 12 checkpoints and the expert')
    evaluate.add_argument('--eval-set', type=Path, required=True)
    evaluate.add_argument('--output-dir', type=Path, required=True)
    evaluate.add_argument('runs', nargs='+', metavar='LABEL=RUN_DIR')
    evaluate.set_defaults(func=_evaluate)
    preflight = subparsers.add_parser('preflight', help='verify saved inputs without running episodes')
    preflight.add_argument('--eval-set', type=Path, required=True)
    preflight.add_argument('runs', nargs='+', metavar='LABEL=RUN_DIR')
    preflight.set_defaults(func=_preflight)
    smoke = subparsers.add_parser(
        'smoke', help='evaluate BC and PPO checkpoints on one matched position/yaw pair')
    smoke.add_argument('--eval-set', type=Path, required=True)
    smoke.add_argument('--expected-sha256', required=True)
    smoke.add_argument('--output-dir', type=Path, required=True)
    smoke.add_argument('--run', action='append', required=True, metavar='LABEL=RUN_DIR')
    smoke.set_defaults(func=_smoke)
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        parser.error(str(error))
    return 2


if __name__ == '__main__':
    sys.exit(main())
