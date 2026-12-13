"""Validate fresh, disjoint evaluation sets for the sustained-imitation PPO study."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


EXPECTED = {
    'development': ('stack_dev_both_sustained_bc_v1.json', 20261210, 50),
    'test': ('stack_test_both_sustained_bc_v1.json', 20261211, 200),
}
RANGES = {
    'jitter_x': 0.05,
    'jitter_y': 0.10,
    'yaw_half_range_rad': 0.7853981633974483,
    'target_jitter_x': 0.04,
    'target_jitter_y': 0.10,
    'min_separation': 0.10,
}


def _pose_key(pose: list[float]) -> tuple[float, ...]:
    values = list(map(float, pose))
    if values[3] < 0:
        values[3:7] = [-value for value in values[3:7]]
    return tuple(round(value, 8) for value in values)


def validate(development: Path, test: Path) -> dict[str, int]:
    seen: dict[str, set[tuple[float, ...]]] = {}
    for role, path in (('development', development), ('test', test)):
        expected_name, expected_seed, expected_count = EXPECTED[role]
        if path.name != expected_name:
            raise ValueError(f'{role}: expected file {expected_name}')
        payload = json.loads(path.read_text(encoding='utf-8'))
        generator = payload.get('generator', {})
        if payload.get('name') != expected_name.removesuffix('.json'):
            raise ValueError(f'{role}: dataset name mismatch')
        if generator.get('seed') != expected_seed or generator.get('n') != expected_count:
            raise ValueError(f'{role}: reserved seed or pose count mismatch')
        for key, value in RANGES.items():
            actual = generator.get(key)
            if not isinstance(actual, (int, float)) or not math.isclose(actual, value, abs_tol=1e-12):
                raise ValueError(f'{role}: {key}={actual!r}, expected {value}')
        poses = payload.get('poses')
        if not isinstance(poses, list) or len(poses) != expected_count:
            raise ValueError(f'{role}: expected {expected_count} poses')
        keys = set()
        for index, pose in enumerate(poses):
            if not isinstance(pose, list) or len(pose) != 9:
                raise ValueError(f'{role}: pose {index} must have nine values')
            if not all(isinstance(value, (int, float)) and math.isfinite(value) for value in pose):
                raise ValueError(f'{role}: pose {index} contains a non-finite value')
            x, y, z, qw, qx, qy, qz, target_x, target_y = map(float, pose)
            if not math.isclose(z, 0.02, abs_tol=1e-8):
                raise ValueError(f'{role}: pose {index} has an unexpected cube height')
            if math.hypot(x - 0.20, y - 0.50) > math.hypot(0.05, 0.10) + 1e-5:
                raise ValueError(f'{role}: pose {index} movable cube is outside the declared range')
            if abs(x - 0.20) > 0.05 + 1e-5 or abs(y - 0.50) > 0.10 + 1e-5:
                raise ValueError(f'{role}: pose {index} movable cube is outside the declared range')
            if abs(target_x - 0.08) > 0.04 + 1e-5 or abs(target_y - 0.50) > 0.10 + 1e-5:
                raise ValueError(f'{role}: pose {index} target is outside the declared range')
            if not math.isclose(math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz), 1.0, abs_tol=1e-5):
                raise ValueError(f'{role}: pose {index} quaternion is not unit length')
            yaw = 2.0 * math.atan2(qz, qw)
            if abs(yaw) > RANGES['yaw_half_range_rad'] + 1e-5:
                raise ValueError(f'{role}: pose {index} yaw is outside +/-45 degrees')
            if math.hypot(x - target_x, y - target_y) < RANGES['min_separation'] - 1e-5:
                raise ValueError(f'{role}: pose {index} violates minimum cube separation')
            key = _pose_key(pose)
            if key in keys:
                raise ValueError(f'{role}: duplicate pose {index}')
            keys.add(key)
        seen[role] = keys
    overlap = seen['development'] & seen['test']
    if overlap:
        raise ValueError(f'development/test overlap: {len(overlap)} poses')
    return {role: len(values) for role, values in seen.items()}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--development', type=Path, required=True)
    parser.add_argument('--test', type=Path, required=True)
    args = parser.parse_args(argv)
    counts = validate(args.development, args.test)
    print(f'SUSTAINED_BC_EVAL_SETS=PASS development={counts["development"]} test={counts["test"]}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
