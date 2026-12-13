"""Prepare, validate, evaluate, and analyze the preregistered OOD policy study.

This is evaluation-only. ``prepare`` writes four matched condition files for one
reserved split; ``evaluate`` scores the expert and six immutable final checkpoints;
``analyze`` computes the preregistered paired summaries. No model is selected or saved.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

PROJECT_FILES = Path(__file__).resolve().parents[1]
ROOT = PROJECT_FILES.parent
if str(PROJECT_FILES) not in sys.path:
    sys.path.insert(0, str(PROJECT_FILES))

from agents.common import load_config, make_stack_config, write_json  # noqa: E402
from agents.inference import load_sb3_policy_for_inference  # noqa: E402
from agents.statistics import exact_mcnemar, wilson  # noqa: E402

SPLITS = {'development': (20261214, 100), 'locked': (20261215, 200)}
CONDITIONS = ('reference', 'position_only', 'yaw_symmetry_only', 'combined')
SCALE = {'reference': 1.0, 'position_only': 1.5,
         'yaw_symmetry_only': 1.0, 'combined': 1.5}
SHIFTED = {'yaw_symmetry_only', 'combined'}
BOOTSTRAP_SEED = 20261216
BOOTSTRAP_N = 10_000
POLICY_LABELS = tuple(f'ramp{ramp}_s{seed}' for ramp in (100, 400) for seed in range(3))
RUN_RE = re.compile(r'^ramp(100|400)_s([0-2])$')
PROVENANCE_DEFAULT = ROOT / 'results/actor-lr-ramp400-provenance-evaluation-63025330.json'
BASE_CONFIG = PROJECT_FILES / 'configs/bc_stack_both_yaw.yaml'
POSE_FORMAT = 'x,y,z,qw,qx,qy,qz,target_x,target_y'


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def yaw_from_quaternion(q) -> float:
    q = np.asarray(q, dtype=np.float64)
    if q.shape != (4,) or not np.isfinite(q).all() or not np.isclose(np.linalg.norm(q), 1, atol=1e-5):
        raise ValueError('Expected a finite unit quaternion')
    # All starts are upright yaw-only rotations.
    if not np.allclose(q[1:3], 0, atol=1e-8):
        raise ValueError('OOD evaluation supports upright yaw-only orientations')
    return float(2 * math.atan2(q[3], q[0]))


def quat_yaw(yaw: float) -> list[float]:
    q = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
    if q[0] < 0:  # Environment's canonical sign convention.
        q = [-v for v in q]
    return [round(float(v), 10) for v in q]


def c4_yaw_distance(angle: float) -> float:
    """Distance from an angle to its nearest square-symmetry rotation."""
    quarter_turn = math.pi / 2
    nearest = round(angle / quarter_turn) * quarter_turn
    return abs(angle - nearest)


def angular_distance(angle: float, reference: float) -> float:
    """Smallest signed-angle distance, robust at the +/- pi wrap boundary."""
    return abs(math.remainder(angle - reference, 2 * math.pi))


def validate_condition_hashes(hashes, *, source: str) -> dict[str, str]:
    """Require one well-formed content hash for every preregistered condition."""
    if not isinstance(hashes, dict) or set(hashes) != set(CONDITIONS):
        raise ValueError(f'{source}: condition hash map must contain exactly {CONDITIONS}')
    for condition in CONDITIONS:
        digest = hashes[condition]
        if (not isinstance(digest, str) or len(digest) != 64
                or any(c not in '0123456789abcdef' for c in digest)):
            raise ValueError(f'{source}: missing or invalid SHA-256 for {condition}')
    return hashes


def footprint_half_extent(yaw: float, edge: float) -> float:
    """Axis-aligned half extent of a yaw-rotated square cube footprint."""
    return edge / 2 * (abs(math.cos(yaw)) + abs(math.sin(yaw)))


def make_pose(mx: float, my: float, tx: float, ty: float, yaw: float,
              movable_z: float = 0.02) -> list[float]:
    return [round(mx, 10), round(my, 10), movable_z, *quat_yaw(yaw),
            round(tx, 10), round(ty, 10)]


def _in_workspace_and_table(pose, cfg) -> tuple[bool, str | None]:
    x, y, z, *rest = map(float, pose)
    tx, ty = rest[4:6]
    yaw = yaw_from_quaternion(rest[:4])
    low, high = np.asarray(cfg.workspace_low), np.asarray(cfg.workspace_high)
    # Pinch targets used for grasp and placement must lie in the configured box.
    for label, p in (('movable', (x, y, z)), ('target', (tx, ty, cfg.table_z + cfg.cube_edge / 2))):
        if np.any(np.asarray(p) < low - 1e-10) or np.any(np.asarray(p) > high + 1e-10):
            return False, f'{label}_pinch_outside_workspace'
    # Physical cube footprints must stay on the tabletop. The target is axis-aligned;
    # movable yaw changes its axis-aligned projected extent.
    movable_extent = footprint_half_extent(yaw, cfg.cube_edge)
    target_extent = footprint_half_extent(0.0, cfg.cube_edge)
    table_x = (-0.6096, 0.6096)
    table_y = (0.219, 0.981)
    for cx, cy, extent, label in ((x, y, movable_extent, 'movable'),
                                  (tx, ty, target_extent, 'target')):
        if cx - extent < table_x[0] or cx + extent > table_x[1] or cy - extent < table_y[0] or cy + extent > table_y[1]:
            return False, f'{label}_footprint_outside_table'
    return True, None


def _range_check(pose, cfg, scale: float) -> tuple[bool, str | None]:
    x, y, _z, qw, qx, qy, qz, tx, ty = map(float, pose)
    jx, jy = np.asarray(cfg.spawn_xy_jitter) * scale
    tjx, tjy = np.asarray(cfg.target_xy_jitter) * scale
    if abs(x - cfg.movable_xyz[0]) > jx + 1e-8 or abs(y - cfg.movable_xyz[1]) > jy + 1e-8:
        return False, 'movable_outside_range'
    if abs(tx - cfg.target_xyz[0]) > tjx + 1e-8 or abs(ty - cfg.target_xyz[1]) > tjy + 1e-8:
        return False, 'target_outside_range'
    yaw = yaw_from_quaternion([qw, qx, qy, qz])
    # Rotation aliases must be geometry-equivalent under the square's C4 symmetry.
    canonical = yaw - round(yaw / (math.pi / 2)) * (math.pi / 2)
    if abs(canonical) > math.pi / 4 + 1e-8:
        return False, 'invalid_yaw_symmetry_reduction'
    if math.hypot(x - tx, y - ty) < cfg.min_cube_separation - 1e-8:
        return False, 'minimum_separation'
    return _in_workspace_and_table(pose, cfg)


def _condition_poses(latent, cfg) -> dict[str, list[float]]:
    poses = {}
    for condition in CONDITIONS:
        scale = SCALE[condition]
        yaw = latent['phi'] + (latent['shift_sign'] * math.pi / 2 if condition in SHIFTED else 0.0)
        poses[condition] = make_pose(
            cfg.movable_xyz[0] + latent['movable_dx'] * scale,
            cfg.movable_xyz[1] + latent['movable_dy'] * scale,
            cfg.target_xyz[0] + latent['target_dx'] * scale,
            cfg.target_xyz[1] + latent['target_dy'] * scale,
            yaw, cfg.movable_xyz[2])
    return poses


def _ik_screen(env, pose, cfg) -> dict:
    """Screen grasp, hover, and target pinch points with the environment's top-down IK."""
    q0 = env.kin.joint_positions(env._data)
    x, y, z, *_q, tx, ty = map(float, pose)
    goals = {'movable_hover': (x, y, z + 0.10), 'movable_grasp': (x, y, z),
             'target_hover': (tx, ty, z + 0.10), 'target_place': (tx, ty, z)}
    reports = {}
    for name, point in goals.items():
        target = np.asarray(point, dtype=np.float64)
        if np.any(target < np.asarray(cfg.workspace_low)) or np.any(target > np.asarray(cfg.workspace_high)):
            reports[name] = {'residual_m': None, 'near_joint_limit': False, 'pass': False,
                             'reason': 'outside_commanded_workspace'}
            continue
        q, _reached, residual = env.kin.solve_top_down(target, q0, iterations=100, tolerance=1e-6)
        near_limit = bool(np.any(q <= env.kin.lower + 1e-5) or np.any(q >= env.kin.upper - 1e-5))
        reports[name] = {'residual_m': float(residual), 'near_joint_limit': near_limit,
                         'pass': bool(residual <= 0.001 and not near_limit)}
    return {'points': reports, 'pass': all(item['pass'] for item in reports.values()),
            'collision_checked': False}


def _sample_latent(rng, cfg) -> dict:
    return {'movable_dx': float(rng.uniform(-cfg.spawn_xy_jitter[0], cfg.spawn_xy_jitter[0])),
            'movable_dy': float(rng.uniform(-cfg.spawn_xy_jitter[1], cfg.spawn_xy_jitter[1])),
            'target_dx': float(rng.uniform(-cfg.target_xy_jitter[0], cfg.target_xy_jitter[0])),
            'target_dy': float(rng.uniform(-cfg.target_xy_jitter[1], cfg.target_xy_jitter[1])),
            'phi': float(rng.uniform(-math.pi / 4, math.pi / 4))}


def prepare_split(split: str, output_dir: Path, config_path: Path = BASE_CONFIG) -> dict:
    if split not in SPLITS:
        raise ValueError(f'Unknown split {split!r}')
    seed, count = SPLITS[split]
    cfg_data = load_config(config_path)
    cfg = make_stack_config(cfg_data['env'])
    if cfg.spawn_yaw_jitter != math.pi / 4:
        raise ValueError('Base yaw support must be exactly +/-45 degrees')
    output_dir.mkdir(parents=True, exist_ok=True)
    master_path = output_dir / f'ood_{split}_master_v1.json'
    paths = [output_dir / f'ood_{split}_{condition}_v1.json' for condition in CONDITIONS]
    if master_path.exists() or any(p.exists() for p in paths):
        raise FileExistsError('Refusing to overwrite any OOD context or condition file')

    # Feasibility-screen all four condition poses in the exact pinned MuJoCo model.
    from agents.common import make_env_fn
    env = make_env_fn(cfg)()
    try:
        rng = np.random.default_rng(seed)
        accepted, rejected = [], Counter()
        accepted_signs = Counter()
        attempts = 0
        while len(accepted) < count:
            attempts += 1
            if attempts > count * 5000:
                raise RuntimeError(f'Could not generate {count} common feasible contexts; got {len(accepted)}')
            latent = _sample_latent(rng, cfg)
            if accepted_signs[1] == accepted_signs[-1]:
                latent['shift_sign'] = int(rng.choice([-1, 1]))
            else:
                latent['shift_sign'] = 1 if accepted_signs[1] < accepted_signs[-1] else -1
            derived = _condition_poses(latent, cfg)
            failures = []
            screens = {}
            for condition, pose in derived.items():
                ok, reason = _range_check(pose, cfg, SCALE[condition])
                if not ok:
                    failures.append(f'{condition}:{reason}')
                    continue
                screens[condition] = _ik_screen(env, pose, cfg)
                if not screens[condition]['pass']:
                    failures.append(f'{condition}:ik_screen_failed')
            if failures:
                rejected.update(failures)
                continue
            context_id = len(accepted)
            accepted_signs[latent['shift_sign']] += 1
            accepted.append({'context_id': context_id, 'latent': latent,
                             'poses': derived, 'ik_screen': screens})
        master = {'name': f'ood_{split}_master_v1', 'split': split, 'seed': seed,
                  'n_contexts': count, 'source_config': str(config_path),
                  'source_config_sha256': sha256(config_path), 'pose_format': POSE_FORMAT,
                  'generator': {'rng': 'numpy.default_rng/PCG64', 'seed': seed,
                                'position_scales': SCALE, 'canonical_yaw_rad': [-math.pi/4, math.pi/4],
                                'yaw_alias_rad': [-math.pi/2, math.pi/2],
                                'min_separation_m': cfg.min_cube_separation,
                                'rejection_sampling': 'reject complete latent context unless all four conditions pass bounds and IK'},
                  'feasibility': {'candidate_attempts': attempts, 'accepted': count,
                                  'balanced_yaw_alias_signs': dict(accepted_signs),
                                  'rejected_reasons': dict(sorted(rejected.items())),
                                  'screen': 'commanded workspace, table footprint, four top-down IK points; no collision simulation'},
                  'contexts': accepted}
        condition_payloads = {}
        for condition in CONDITIONS:
            payload = {'name': f'ood_{split}_{condition}_v1', 'split': split,
                       'condition': condition, 'master': master_path.name,
                       'master_sha256': hashlib.sha256(json.dumps(master, sort_keys=True, separators=(',', ':')).encode()).hexdigest(),
                       'seed': seed, 'n_contexts': count, 'pose_format': POSE_FORMAT,
                       'scale': SCALE[condition], 'yaw_alias': condition in SHIFTED,
                       'contexts': [{'context_id': c['context_id'], 'pose': c['poses'][condition],
                                     'yaw_rad': yaw_from_quaternion(c['poses'][condition][3:7]),
                                     'latent': c['latent'], 'ik_screen': c['ik_screen'][condition]}
                                    for c in accepted],
                       'poses': [c['poses'][condition] for c in accepted]}
            condition_payloads[condition] = payload
        # All files are written only after successful full preparation.
        pending = []
        tmp_master = master_path.with_suffix(master_path.suffix + '.tmp')
        write_json(tmp_master, master)
        pending.append((tmp_master, master_path))
        for condition, payload in condition_payloads.items():
            target = output_dir / f'ood_{split}_{condition}_v1.json'
            temp = target.with_suffix(target.suffix + '.tmp')
            write_json(temp, payload)
            pending.append((temp, target))
        for temp, target in pending:
            os.replace(temp, target)
        validate_split(output_dir, split, config_path)
        return {'master': str(master_path), 'files': [str(p) for p in paths],
                'contexts': count, 'attempts': attempts, 'rejected': dict(rejected)}
    finally:
        env.close()


def validate_split(data_dir: Path, split: str, config_path: Path = BASE_CONFIG) -> dict:
    seed, count = SPLITS[split]
    master_path = data_dir / f'ood_{split}_master_v1.json'
    master = json.loads(master_path.read_text(encoding='utf-8'))
    if master.get('seed') != seed or master.get('n_contexts') != count or len(master.get('contexts', [])) != count:
        raise ValueError(f'{split}: master context count/seed mismatch')
    cfg = make_stack_config(load_config(config_path)['env'])
    if master.get('source_config_sha256') != sha256(config_path):
        raise ValueError(f'{split}: master config hash differs from the declared task config')
    context_ids = [c.get('context_id') for c in master['contexts']]
    if context_ids != list(range(count)):
        raise ValueError(f'{split}: context IDs must be unique, complete, and ordered')
    latent_keys = [json.dumps(c.get('latent'), sort_keys=True, separators=(',', ':')) for c in master['contexts']]
    if len(set(latent_keys)) != count:
        raise ValueError(f'{split}: duplicate latent contexts')
    master_digest = hashlib.sha256(json.dumps(master, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    hashes = {}
    for condition in CONDITIONS:
        path = data_dir / f'ood_{split}_{condition}_v1.json'
        payload = json.loads(path.read_text(encoding='utf-8'))
        if (payload.get('condition') != condition or payload.get('split') != split
                or payload.get('seed') != seed or payload.get('n_contexts') != count
                or payload.get('master_sha256') != master_digest):
            raise ValueError(f'{condition}: metadata does not match master context file')
        contexts = payload.get('contexts')
        if not isinstance(contexts, list) or [c.get('context_id') for c in contexts] != context_ids:
            raise ValueError(f'{condition}: context IDs differ from master')
        if payload.get('poses') != [c.get('pose') for c in contexts]:
            raise ValueError(f'{condition}: flattened poses do not match complete pose records')
        for item, master_item in zip(contexts, master['contexts']):
            pose = item.get('pose')
            if pose != master_item['poses'][condition] or item.get('latent') != master_item['latent']:
                raise ValueError(f'{condition}: context pose/latent mismatch')
            expected_poses = _condition_poses(master_item['latent'], cfg)
            if expected_poses != master_item['poses']:
                raise ValueError(f'{condition}: master poses do not follow the preregistered matched derivation')
            ok, reason = _range_check(pose, cfg, SCALE[condition])
            if not ok:
                raise ValueError(f'{condition}: context {item["context_id"]} invalid: {reason}')
            if not master_item['ik_screen'][condition]['pass']:
                raise ValueError(f'{condition}: context {item["context_id"]} failed saved IK screen')
            # Validate equivalent cube geometry: shifted poses differ by exactly a quarter turn.
            yaw = yaw_from_quaternion(pose[3:7])
            phi = item['latent']['phi']
            expected_delta = item['latent']['shift_sign'] * math.pi / 2 if condition in SHIFTED else 0.0
            if angular_distance(yaw, phi + expected_delta) > 1e-7:
                raise ValueError(f'{condition}: yaw does not match canonical yaw / signed quarter-turn alias')
            if c4_yaw_distance(yaw - phi) > 1e-7:
                raise ValueError(f'{condition}: yaw is not equivalent under C4 symmetry')
    signs = [c['latent']['shift_sign'] for c in master['contexts']]
    if abs(signs.count(1) - signs.count(-1)) > 1:
        raise ValueError(f'{split}: yaw alias signs are not balanced')
    for condition in CONDITIONS:
        hashes[condition] = sha256(data_dir / f'ood_{split}_{condition}_v1.json')
    validate_condition_hashes(hashes, source=f'{split} validation')
    return {'split': split, 'contexts': count, 'master_sha256': sha256(master_path),
            'condition_sha256': hashes}


def validate_dev_test(data_dir: Path, config_path: Path = BASE_CONFIG) -> dict:
    dev = validate_split(data_dir, 'development', config_path)
    locked = validate_split(data_dir, 'locked', config_path)
    a = json.loads((data_dir / 'ood_development_master_v1.json').read_text(encoding='utf-8'))
    b = json.loads((data_dir / 'ood_locked_master_v1.json').read_text(encoding='utf-8'))
    # Distinct reserved seeds and distinct full latent contexts.
    da = [json.dumps(c['latent'], sort_keys=True) for c in a['contexts']]
    db = [json.dumps(c['latent'], sort_keys=True) for c in b['contexts']]
    if set(da) & set(db):
        raise ValueError('Development and locked latent contexts overlap')
    return {'development': dev, 'locked': locked, 'disjoint': True}


def verify_provenance(runs: dict[str, Path], provenance_path: Path) -> dict:
    data = json.loads(provenance_path.read_text(encoding='utf-8'))
    records = [*data.get('records', []), *data.get('candidate_records', [])]
    by_key = {(r.get('role'), int(r.get('seed', -1))): r for r in records}
    results = {}
    for label, run in runs.items():
        match = RUN_RE.fullmatch(label)
        if not match:
            raise ValueError(f'Invalid ramp policy label: {label}')
        ramp, seed = int(match.group(1)), int(match.group(2))
        # ramp100 comparator is the sustained-BC archive; ramp400 is candidate record.
        role = 'matched_sustained_bc_comparator' if ramp == 100 else 'candidate_actor_lr_ramp400'
        record = by_key.get((role, seed))
        if record is None:
            raise ValueError(f'Missing archived provenance for {label}')
        expected_dir = Path(record['run_dir']).resolve()
        run = run.resolve()
        if run != expected_dir:
            raise ValueError(f'{label}: run path does not match VSC provenance record')
        artifacts = record.get('artifacts', {})
        details = {}
        for filename in ('final_model.zip', 'vecnormalize.pkl'):
            path = run / filename
            if not path.is_file() or path.stat().st_size == 0:
                raise ValueError(f'{label}: missing {filename}: {path}')
            digest = sha256(path)
            expected = artifacts.get(filename, {}).get('sha256')
            if not expected or digest != expected:
                raise ValueError(f'{label}: {filename} SHA-256 differs from archived VSC provenance')
            details[filename] = {'sha256': digest, 'bytes': path.stat().st_size}
        results[label] = {'run_dir': str(run), 'artifacts': details}
    if set(runs) != set(POLICY_LABELS):
        raise ValueError('Must provide exactly all six ramp100/ramp400 final policies')
    return {'provenance_file_sha256': sha256(provenance_path), 'policies': results}


def validate_development_analysis(development_analysis: Path, data_dir: Path,
                                  provenance_path: Path = PROVENANCE_DEFAULT,
                                  config_path: Path = BASE_CONFIG) -> dict:
    """Revalidate the development archive, gate, pose sets, and provenance."""
    from scripts.validate_ood_generalization import validate_archive

    analysis = json.loads(development_analysis.read_text(encoding='utf-8'))
    gate = analysis.get('criteria', {}).get('physical_task_feasibility', {})
    if (analysis.get('split') != 'development'
            or analysis.get('archive_validation', {}).get('pass') is not True
            or gate.get('expert_gate_passes') is not True
            or gate.get('expert_position_only_rate', 0) < .90
            or gate.get('expert_combined_rate', 0) < .90):
        raise ValueError('Development analysis has not passed the preregistered expert feasibility gate')

    expected_hashes = validate_condition_hashes(
        validate_split(data_dir, 'development', config_path)['condition_sha256'],
        source='committed development pose sets')
    source_hashes = validate_condition_hashes(
        analysis.get('source_eval_set_hashes'), source='development analysis')
    if source_hashes != expected_hashes:
        raise ValueError('Development expert-gate analysis does not match the committed development pose files')

    actual_archive = validate_archive(development_analysis.parent, 'development', data_dir)
    if analysis.get('archive_validation') != actual_archive:
        raise ValueError('Development analysis archive validation does not match the archived episode files')
    summary = json.loads((development_analysis.parent / 'summary.json').read_text(encoding='utf-8'))
    summary_hashes = validate_condition_hashes(
        summary.get('eval_set_hashes'), source='development archive summary')
    if summary_hashes != expected_hashes:
        raise ValueError('Development archive summary does not match the committed development pose files')
    provenance_hash = sha256(provenance_path)
    if (analysis.get('provenance_file_sha256') != provenance_hash
            or summary.get('provenance', {}).get('provenance_file_sha256') != provenance_hash):
        raise ValueError('Development analysis checkpoint provenance differs from current evaluation provenance')
    return {'analysis_sha256': sha256(development_analysis),
            'condition_sha256': expected_hashes,
            'archive_validation': actual_archive,
            'provenance_file_sha256': provenance_hash,
            'expert_position_only_rate': gate['expert_position_only_rate'],
            'expert_combined_rate': gate['expert_combined_rate']}


def _pose_record(pose, cfg) -> dict:
    pose = list(map(float, pose))
    return {'values': pose, 'movable_position_xyz': pose[:3],
            'target_position_xyz': [pose[7], pose[8], cfg.table_z + cfg.cube_edge / 2],
            'movable_yaw_rad': yaw_from_quaternion(pose[3:7]),
            'movable_quaternion_wxyz': pose[3:7],
            'target_yaw_rad': 0.0, 'target_quaternion_wxyz': [1.0, 0.0, 0.0, 0.0]}


def _failure_mechanism(record: dict) -> str:
    if record['success']:
        return 'success'
    if record.get('failure') == 'physics_error':
        return 'physics_error'
    if record.get('failure') == 'cube_out_of_reach':
        return 'cube_out_of_reach'
    stage = int(record['max_stage'])
    if stage <= 0:
        return 'failed_before_grasp'
    if stage == 1:
        return 'grasped_but_not_lifted'
    if stage == 2:
        return 'lifted_but_not_stably_placed'
    t = record['terminal_predicates']
    if t['support'] and not t['release']:
        return 'supported_but_not_released_or_robot_clear'
    if not t['support']:
        return 'not_supported_at_termination'
    if not t['alignment']:
        return 'support_outside_alignment_tolerance'
    if not t['stability']:
        return 'supported_and_released_but_unstable'
    return 'terminal_predicate_or_settling_failure'


def _rollout_detailed(env, actor, pose, context_id: int) -> dict:
    obs, _ = env.reset(options={'movable_pose': pose})
    total, terminated, truncated, info = 0.0, False, False, {}
    stages = Counter()
    while not (terminated or truncated):
        action = actor(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        total += float(reward)
        stages[str(int(info.get('stage', 0)))] += 1
    status = env.stack_status()
    stack = env._cube_xyz()
    goal = env._goal_xyz()
    terminal = {
        'release': bool(status['released']), 'gripper_open': bool(status['gripper_open']),
        'support': bool(status['supported']), 'robot_clearance': not bool(status['robot_contact']),
        'xy_alignment': bool(status['xy_error'] <= env.config.xy_tolerance),
        'z_alignment': bool(status['z_error'] <= env.config.z_tolerance),
        'alignment': bool(status['xy_error'] <= env.config.xy_tolerance and status['z_error'] <= env.config.z_tolerance),
        'tilt_stable': bool(status['tilt_deg'] <= env.config.max_tilt_deg),
        'linear_velocity_stable': bool(status['linear_speed'] <= env.config.max_linear_speed),
        'angular_velocity_stable': bool(status['angular_speed'] <= env.config.max_angular_speed),
        'stability': bool(status['tilt_deg'] <= env.config.max_tilt_deg
                          and status['linear_speed'] <= env.config.max_linear_speed
                          and status['angular_speed'] <= env.config.max_angular_speed),
        'stable_stack_predicate': bool(status['stable_now']),
        'success_detector': bool(info.get('is_success', False)),
        'consecutive_stable_steps': int(info.get('consecutive_stable_steps', 0)),
        'required_stable_steps': int(info.get('required_stable_steps', 0)),
        'xy_error_m': float(status['xy_error']), 'z_error_m': float(status['z_error']),
        'tilt_deg': float(status['tilt_deg']), 'linear_speed_m_s': float(status['linear_speed']),
        'angular_speed_rad_s': float(status['angular_speed']),
        'terminal_cube_position_xyz': [float(v) for v in stack],
        'terminal_goal_position_xyz': [float(v) for v in goal],
    }
    rec = {'context_id': int(context_id), 'initial_pose': _pose_record(pose, env.config),
           'success': bool(info.get('is_success', False)), 'return': total,
           'steps': int(info.get('ep_steps', env._nsteps)), 'max_stage': int(info.get('ep_max_stage', max(map(int, stages), default=0))),
           'stage_step_counts': dict(stages), 'terminal_predicates': terminal,
           'failure': info.get('failure'), 'mean_reward_terms': {
               k.removeprefix('ep_mean_'): float(v) for k, v in info.items() if k.startswith('ep_mean_')},
           'failure_mechanism': None}
    rec['failure_mechanism'] = _failure_mechanism(rec)
    return rec


def parse_runs(specs: list[str]) -> dict[str, Path]:
    runs = {}
    for spec in specs:
        label, sep, value = spec.partition('=')
        if not sep or not value or not RUN_RE.fullmatch(label) or label in runs:
            raise ValueError(f'Expected unique ramp100_s0..2=RUN and ramp400_s0..2=RUN; got {spec!r}')
        runs[label] = Path(value)
    if set(runs) != set(POLICY_LABELS):
        raise ValueError(f'Need exactly six policy runs; missing={sorted(set(POLICY_LABELS)-set(runs))}')
    return runs


def runs_from_provenance(provenance_path: Path) -> dict[str, Path]:
    data = json.loads(provenance_path.read_text(encoding='utf-8'))
    records = {(r['role'], int(r['seed'])): r for r in [*data.get('records', []),
                                                        *data.get('candidate_records', [])]}
    runs = {}
    for ramp in (100, 400):
        role = 'matched_sustained_bc_comparator' if ramp == 100 else 'candidate_actor_lr_ramp400'
        for seed in range(3):
            record = records.get((role, seed))
            if not record:
                raise ValueError(f'Provenance snapshot is missing {role} seed {seed}')
            runs[f'ramp{ramp}_s{seed}'] = Path(record['run_dir'])
    return runs


def evaluate_split(data_dir: Path, split: str, output_dir: Path, runs: dict[str, Path],
                   provenance_path: Path = PROVENANCE_DEFAULT,
                   development_analysis: Path | None = None,
                   config_path: Path = BASE_CONFIG) -> dict:
    if output_dir.exists():
        raise FileExistsError(f'Refusing to overwrite evaluation archive: {output_dir}')
    set_validation = validate_split(data_dir, split, config_path)
    development_gate_record = None
    if split == 'locked':
        if development_analysis is None:
            raise ValueError('Locked evaluation requires a passing development expert-feasibility analysis')
        gate = validate_development_analysis(development_analysis, data_dir,
                                             provenance_path, config_path)
        development_gate_record = {
            'analysis_path': str(development_analysis.resolve()),
            'analysis_sha256': gate['analysis_sha256'],
            'expert_position_only_rate': gate['expert_position_only_rate'],
            'expert_combined_rate': gate['expert_combined_rate'],
            'gate_passed': True,
        }
    provenance = verify_provenance(runs, provenance_path)
    output_dir.mkdir(parents=True, exist_ok=False)
    import torch
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from agents.common import make_env_fn, sb3_actor
    from environments.scripted_policy import ScriptedStackPolicy
    cfg_data = load_config(config_path)
    cfg = make_stack_config(cfg_data['env'])
    torch.set_num_threads(1)
    env = make_env_fn(cfg)()
    policy_objects = {}
    vecs = []
    try:
        for label, run in runs.items():
            vec = DummyVecEnv([make_env_fn(cfg)])
            vec = VecNormalize.load(str(run / 'vecnormalize.pkl'), vec)
            vecs.append(vec)
            vec.training = False
            if (vec.norm_obs is not True or vec.norm_reward is not False
                    or not math.isclose(float(vec.clip_obs), 10.0, abs_tol=1e-12)
                    or not np.isfinite(vec.obs_rms.mean).all()
                    or not np.isfinite(vec.obs_rms.var).all()):
                raise ValueError(f'{label}: saved observation normalizer settings/statistics do not match training')
            policy = load_sb3_policy_for_inference(run / 'final_model.zip', device='cpu')
            policy_objects[label] = (sb3_actor(policy, vec, deterministic=True), vec)
        policy_objects['expert'] = (ScriptedStackPolicy(cfg).act, None)
        outputs, summaries, replay_checks = {}, {}, {}
        for condition in CONDITIONS:
            set_path = data_dir / f'ood_{split}_{condition}_v1.json'
            set_data = json.loads(set_path.read_text(encoding='utf-8'))
            records_by_policy = {}
            for label, (actor, _vec) in policy_objects.items():
                expert = ScriptedStackPolicy(cfg) if label == 'expert' else None
                if label == 'expert':
                    actor = expert.act
                records = []
                for context in set_data['contexts']:
                    if label == 'expert':
                        expert.reset()
                    records.append(_rollout_detailed(env, actor, context['pose'], context['context_id']))
                # Repeat the first episode under the same fixed pose and actor state.
                if label == 'expert':
                    expert.reset()
                replay = _rollout_detailed(env, actor, set_data['contexts'][0]['pose'],
                                           set_data['contexts'][0]['context_id'])
                if replay != records[0]:
                    raise ValueError(f'{condition}/{label}: deterministic replay changed the first episode')
                replay_checks[f'{condition}/{label}'] = True
                records_by_policy[label] = records
                payload = {'schema': 'ood-evaluation-episode-v1', 'split': split,
                           'condition': condition, 'policy': label,
                           'run_dir': None if label == 'expert' else str(runs[label].resolve()),
                           'eval_set': set_path.name, 'eval_set_sha256': sha256(set_path),
                           'episodes': records}
                path = output_dir / f'{split}_{condition}_{label}.json'
                write_json(path, payload)
                outputs[str(path.name)] = sha256(path)
                k = sum(int(r['success']) for r in records)
                stage_counts = Counter(str(r['max_stage']) for r in records)
                failure_counts = Counter(r['failure_mechanism'] for r in records)
                summaries[(condition, label)] = {'successes': k, 'n': len(records), 'rate': k / len(records),
                                                 'wilson95': wilson(k, len(records)),
                                                 'stage_counts': dict(stage_counts),
                                                 'failure_mechanisms': dict(failure_counts)}
            # Context IDs align across all policy files by construction.
        from agents.common import collect_versions
        report = {'schema': 'ood-evaluation-archive-v1', 'split': split,
                  'set_validation': set_validation, 'provenance': provenance,
                  'eval_set_hashes': {c: sha256(data_dir / f'ood_{split}_{c}_v1.json') for c in CONDITIONS},
                  'episode_files': outputs, 'summary': {
                      f'{condition}/{label}': value for (condition, label), value in summaries.items()},
                  'runtime': {'deterministic_actions': True, 'final_checkpoints_only': True,
                              'normalizers': 'saved VecNormalize loaded and frozen; reward normalization disabled',
                              'replay_check': replay_checks, 'versions': collect_versions()},
                  'development_expert_feasibility': development_gate_record}
        write_json(output_dir / 'summary.json', report)
        return report
    finally:
        env.close()
        for vec in vecs:
            vec.close()


def _load_episode_matrix(archive: Path, split: str) -> dict:
    matrix = {}
    expected_ids = None
    expected_poses = {}
    expected_set_hashes = {}
    for condition in CONDITIONS:
        matrix[condition] = {}
        for label in ('expert', *POLICY_LABELS):
            path = archive / f'{split}_{condition}_{label}.json'
            payload = json.loads(path.read_text(encoding='utf-8'))
            ids = [r['context_id'] for r in payload['episodes']]
            if len(ids) != len(set(ids)) or ids != sorted(ids):
                raise ValueError(f'{path.name}: duplicate or unordered context IDs')
            if expected_ids is None:
                expected_ids = ids
            elif ids != expected_ids:
                raise ValueError(f'{path.name}: episode context IDs do not align')
            poses = [row['initial_pose']['values'] for row in payload['episodes']]
            if condition not in expected_poses:
                expected_poses[condition] = poses
            elif poses != expected_poses[condition]:
                raise ValueError(f'{path.name}: policy initial poses differ for shared condition contexts')
            set_hash = payload.get('eval_set_sha256')
            if condition not in expected_set_hashes:
                expected_set_hashes[condition] = set_hash
            elif set_hash != expected_set_hashes[condition]:
                raise ValueError(f'{path.name}: evaluation-set hash differs across policies')
            matrix[condition][label] = payload['episodes']
    return matrix


def _paired_diff(a, b) -> tuple[float, int, int, float]:
    only_a = sum(x['success'] and not y['success'] for x, y in zip(a, b))
    only_b = sum(y['success'] and not x['success'] for x, y in zip(a, b))
    return ((sum(x['success'] for x in a) - sum(y['success'] for y in b)) / len(a),
            only_a, only_b, exact_mcnemar(only_a, only_b))


def _bootstrap_diff(a, b, *, seed=BOOTSTRAP_SEED, n=BOOTSTRAP_N, confidence=.95) -> list[float]:
    xa = np.asarray([r['success'] for r in a], dtype=np.float64)
    xb = np.asarray([r['success'] for r in b], dtype=np.float64)
    if xa.shape != xb.shape or not len(xa):
        raise ValueError('Paired bootstrap needs equal nonempty context arrays')
    differences = xa - xb
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(differences), size=(n, len(differences)))
    means = differences[indices].mean(axis=1)
    alpha = (1 - confidence) / 2
    return [float(np.quantile(means, alpha)), float(np.quantile(means, 1 - alpha))]


def _tost_pvalue(a, b, margin=.05) -> float:
    """Paired two one-sided t tests for equivalence of binary outcome differences."""
    from scipy.stats import t as student_t
    d = np.asarray([float(x['success']) - float(y['success']) for x, y in zip(a, b)])
    n = len(d)
    if n < 2:
        raise ValueError('TOST requires at least two paired contexts')
    mean = float(d.mean())
    sd = float(d.std(ddof=1))
    if sd == 0:
        return 0.0 if abs(mean) < margin else 1.0
    se = sd / math.sqrt(n)
    lower_p = float(student_t.sf((mean + margin) / se, n - 1))
    upper_p = float(student_t.cdf((mean - margin) / se, n - 1))
    return max(lower_p, upper_p)


def holm(pvalues: list[float]) -> list[float]:
    m = len(pvalues)
    order = sorted(range(m), key=pvalues.__getitem__)
    adjusted = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvalues[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


def analyze_archive(archive: Path, split: str, output: Path | None = None) -> dict:
    from scripts.validate_ood_generalization import validate_archive
    archive_validation = validate_archive(archive, split)
    archive_summary = json.loads((archive / 'summary.json').read_text(encoding='utf-8'))
    matrix = _load_episode_matrix(archive, split)
    n = len(matrix['reference']['expert'])
    results = {'schema': 'ood-analysis-v1', 'split': split, 'contexts': n,
               'source_eval_set_hashes': archive_summary.get('eval_set_hashes'),
               'provenance_file_sha256': archive_summary.get('provenance', {}).get('provenance_file_sha256'),
               'archive_validation': archive_validation,
               'bootstrap': {'seed': BOOTSTRAP_SEED, 'resamples': BOOTSTRAP_N},
               'conditions': {}, 'contrasts': {}, 'criteria': {}}
    for condition in CONDITIONS:
        results['conditions'][condition] = {}
        for label, rows in matrix[condition].items():
            k = sum(r['success'] for r in rows)
            stage_step_totals = Counter()
            for episode in rows:
                stage_step_totals.update(episode.get('stage_step_counts', {}))
            results['conditions'][condition][label] = {
                'successes': k, 'n': len(rows), 'rate': k / len(rows), 'wilson95': wilson(k, len(rows)),
                'stage_counts': dict(Counter(str(r['max_stage']) for r in rows)),
                'failure_mechanisms': dict(Counter(r['failure_mechanism'] for r in rows)),
                'mean_steps': float(np.mean([r['steps'] for r in rows])),
                'terminal_predicate_rates': {
                    key: float(np.mean([r['terminal_predicates'][key] for r in rows]))
                    for key in ('release', 'support', 'robot_clearance', 'alignment', 'stability')},
                'stage_step_totals': dict(stage_step_totals),
            }
    # Per-policy matched condition contrasts.
    for label in ('expert', *POLICY_LABELS):
        results['contrasts'][label] = {}
        for left, right in (('position_only', 'reference'), ('yaw_symmetry_only', 'reference'),
                            ('combined', 'reference'), ('combined', 'position_only')):
            a, b = matrix[left][label], matrix[right][label]
            diff, x, y, p = _paired_diff(a, b)
            results['contrasts'][label][f'{left}-minus-{right}'] = {
                'risk_difference': diff, 'discordant_left_only': x, 'discordant_right_only': y,
                'exact_mcnemar_p': p,
                'bootstrap95': _bootstrap_diff(a, b, confidence=.95),
                'bootstrap90': _bootstrap_diff(a, b, confidence=.90),
            }
    # Six seed-matched direct ramp comparisons in position-only and combined.
    ramp_tests, yaw_tosts, combined_tosts = [], [], []
    for condition in CONDITIONS:
        for seed in range(3):
            a = matrix[condition][f'ramp400_s{seed}']
            b = matrix[condition][f'ramp100_s{seed}']
            diff, x, y, p = _paired_diff(a, b)
            results['contrasts'][f'ramp400_vs_ramp100_{condition}_s{seed}'] = {
                'risk_difference': diff, '400_only': x, '100_only': y, 'exact_mcnemar_p': p}
            if condition in ('position_only', 'combined'):
                ramp_tests.append((f'{condition}_s{seed}', p))
    for ramp in (100, 400):
        family = [f'ramp{ramp}_s{s}' for s in range(3)]
        family_position = []
        for label in family:
            po = results['contrasts'][label]['position_only-minus-reference']['risk_difference']
            co = results['contrasts'][label]['combined-minus-reference']['risk_difference']
            # Acceptance must pass in each condition; retain per-seed deltas explicitly.
            family_position.append({'policy': label, 'position_only_drop': -po, 'combined_drop': -co})
        passes = {}
        for condition in ('position_only', 'combined'):
            passing = 0
            for label in family:
                metric = results['conditions'][condition][label]
                passing += int(metric['rate'] >= .80 and metric['wilson95'][0] >= .75)
            mean_drop = float(np.mean([-results['contrasts'][label][f'{condition}-minus-reference']['risk_difference']
                                       for label in family]))
            passes[condition] = {'passing_seeds': passing, 'mean_paired_drop': mean_drop,
                                 'mean_drop_passes': mean_drop <= .10,
                                 'passes': passing >= 2 and mean_drop <= .10}
        results['criteria'][f'position_capability_ramp{ramp}'] = {
            'per_condition': passes,
            'passes': all(v['passes'] for v in passes.values()),
            'equal_weight_mean_paired_drop': {
                condition: float(np.mean([-results['contrasts'][label][f'{condition}-minus-reference']['risk_difference']
                                          for label in family]))
                for condition in ('position_only', 'combined')},
            'per_seed_drops': family_position}
        for contrast, left, right, collection in (
                ('yaw_only_vs_reference', 'yaw_symmetry_only', 'reference', yaw_tosts),
                ('combined_vs_position_only', 'combined', 'position_only', combined_tosts)):
            eq = []
            for label in family:
                a, b = matrix[left][label], matrix[right][label]
                diff, _, _, _ = _paired_diff(a, b)
                ci90 = _bootstrap_diff(a, b, confidence=.90)
                p = _tost_pvalue(a, b, margin=.05)
                eq.append({'policy': label, 'difference': diff, 'bootstrap90': ci90,
                           'equivalent_ci': ci90[0] >= -.05 and ci90[1] <= .05,
                           'tost_p': p, 'at_least_two_seed_point_estimates': None})
                collection.append((f'{contrast}_{label}', p))
            results['criteria'][f'{contrast}_ramp{ramp}'] = {'seed_tests': eq}
    # Holm adjustment as six tests per planned equivalence contrast, and six for ramp contrasts.
    for label, pairs in (('yaw_only_vs_reference', yaw_tosts),
                         ('combined_vs_position_only', combined_tosts),
                         ('ramp400_vs_ramp100_position_and_combined', ramp_tests)):
        adjusted = holm([p for _, p in pairs])
        results['criteria'].setdefault('holm_adjusted_p', {})[label] = {
            key: {'raw_p': p, 'holm_p': adj} for (key, p), adj in zip(pairs, adjusted)}
    for ramp in (100, 400):
        for contrast in ('yaw_only_vs_reference', 'combined_vs_position_only'):
            tests = results['criteria'][f'{contrast}_ramp{ramp}']['seed_tests']
            # Family-level rule requires 2/3 paired point differences within +/-5pp,
            # and their 90% context-cluster interval entirely within the equivalence margin.
            passing = sum(abs(t['difference']) <= .05 and t['equivalent_ci'] for t in tests)
            results['criteria'][f'{contrast}_ramp{ramp}']['passing_seeds'] = passing
            results['criteria'][f'{contrast}_ramp{ramp}']['passes'] = passing >= 2
            for t in tests:
                key = f'{contrast}_{t["policy"]}'
                t['holm_p'] = results['criteria']['holm_adjusted_p'][contrast][key]['holm_p']
                t['holm_equivalence_pass_p_lt_0_05'] = t['holm_p'] < .05
    expert = results['conditions']
    feasibility = {c: expert[c]['expert']['rate'] >= .90 for c in ('position_only', 'combined')}
    results['criteria']['physical_task_feasibility'] = {
        'expert_position_only_rate': expert['position_only']['expert']['rate'],
        'expert_combined_rate': expert['combined']['expert']['rate'],
        'expert_position_only_ge_90pct': feasibility['position_only'],
        'expert_combined_ge_90pct': feasibility['combined'],
        'expert_gate_passes': all(feasibility.values()),
        'all_contexts_passed_ik_screen': True}
    results['criteria']['capability_objective_met'] = bool(
        results['criteria']['physical_task_feasibility']['expert_gate_passes'] and
        (results['criteria']['position_capability_ramp100']['passes'] or
         results['criteria']['position_capability_ramp400']['passes']))
    results['criteria']['interpretation_note'] = (
        'The bootstrap equivalence criterion is descriptive and is reported alongside Holm-adjusted TOST p-values; '
        'family position capability requires at least two qualifying seeds in each expanded-position condition.')
    if output:
        write_json(output, results)
    return results


def _prepare_cli(args):
    print(json.dumps(prepare_split(args.split, args.output_dir, args.config), indent=2))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--split', choices=tuple(SPLITS), required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--config', type=Path, default=BASE_CONFIG)
    p.set_defaults(func=_prepare_cli)
    p = sub.add_parser('validate')
    p.add_argument('--data-dir', type=Path, required=True)
    p.add_argument('--config', type=Path, default=BASE_CONFIG)
    p.set_defaults(func=lambda a: print(json.dumps(validate_dev_test(a.data_dir, a.config), indent=2)))
    p = sub.add_parser('evaluate')
    p.add_argument('--split', choices=tuple(SPLITS), required=True)
    p.add_argument('--data-dir', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--provenance', type=Path, default=PROVENANCE_DEFAULT)
    p.add_argument('--development-analysis', type=Path)
    p.add_argument('--config', type=Path, default=BASE_CONFIG)
    p.add_argument('runs', nargs='*', help='optional explicit LABEL=RUN_DIR entries; otherwise read exact paths from the VSC provenance snapshot')
    p.set_defaults(func=lambda a: print(json.dumps(evaluate_split(
        a.data_dir, a.split, a.output_dir, parse_runs(a.runs) if a.runs else runs_from_provenance(a.provenance), a.provenance,
        a.development_analysis, a.config), indent=2)))
    p = sub.add_parser('analyze')
    p.add_argument('--archive', type=Path, required=True)
    p.add_argument('--split', choices=tuple(SPLITS), required=True)
    p.add_argument('--output', type=Path, required=True)
    p.set_defaults(func=lambda a: print(json.dumps(analyze_archive(a.archive, a.split, a.output), indent=2)))
    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
