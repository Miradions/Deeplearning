"""Validate that the yaw experiment's expert, development, and test sets are independent."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def pose_key(pose):
    """Represent physical starts, identifying q and -q as the same orientation."""
    values = np.asarray(pose, dtype=np.float64).copy()
    q = values[3:7]
    if q[0] < 0:
        values[3:7] *= -1
    return tuple(np.round(values, 8))


def validate(paths):
    datasets = []
    seeds = set()
    expected = {
        'jitter_x': 0.05,
        'jitter_y': 0.10,
        'yaw_half_range_rad': 0.7853981633974483,
        'target_jitter_x': 0.04,
        'target_jitter_y': 0.10,
        'min_separation': 0.10,
    }
    for role, path in paths:
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        generator = data['generator']
        seed = int(generator['seed'])
        if seed in seeds:
            raise ValueError(f'{role}: seed {seed} is reused across evaluation sets')
        seeds.add(seed)
        role_expected = dict(expected)
        if role == 'control_expert':
            role_expected['yaw_half_range_rad'] = 0.0
        if any(not np.isclose(generator[key], value, atol=1e-12) for key, value in role_expected.items()):
            raise ValueError(f'{role}: generator ranges do not match the predeclared combined distribution')
        poses = data['poses']
        wanted = {'expert': 100, 'control_expert': 100, 'development': 50, 'test': 200}[role]
        if len(poses) != wanted or any(len(pose) != 9 for pose in poses):
            raise ValueError(f'{role}: expected {wanted} nine-value poses')
        keys = [pose_key(pose) for pose in poses]
        if len(set(keys)) != len(keys):
            raise ValueError(f'{role}: duplicate poses within set')
        for pose in poses:
            yaw = 2 * np.arctan2(pose[6], pose[3])
            yaw_limit = 0.0 if role == 'control_expert' else 0.7853981633974483
            if not -yaw_limit - 1e-6 <= yaw <= yaw_limit + 1e-6:
                raise ValueError(f'{role}: movable yaw is outside +/-45 degrees')
            if np.hypot(pose[0] - pose[7], pose[1] - pose[8]) < 0.10:
                raise ValueError(f'{role}: cube separation is below 10 cm')
        datasets.append((role, set(keys)))
    for i, (role_a, poses_a) in enumerate(datasets):
        for role_b, poses_b in datasets[i + 1:]:
            overlap = poses_a & poses_b
            if overlap:
                raise ValueError(f'{role_a}/{role_b}: {len(overlap)} overlapping reset poses')
    return {role: len(poses) for role, poses in datasets}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--expert', type=Path, required=True)
    parser.add_argument('--development', type=Path, required=True)
    parser.add_argument('--test', type=Path, required=True)
    parser.add_argument('--control-expert', type=Path, required=True)
    args = parser.parse_args()
    counts = validate([('expert', args.expert), ('control_expert', args.control_expert),
                       ('development', args.development), ('test', args.test)])
    print('Validated disjoint evaluation sets:', counts)


if __name__ == '__main__':
    main()
