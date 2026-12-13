"""Validate the reserved actor-LR-ramp-400 development and locked pose sets."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

EXPECTED = {
    'development': ('stack_dev_both_yaw_actor_ramp400_v1.json', 20261212, 50),
    'test': ('stack_test_both_yaw_actor_ramp400_v1.json', 20261213, 200),
}
RANGES = {'jitter_x': 0.05, 'jitter_y': 0.10,
          'yaw_half_range_rad': 0.7853981633974483,
          'target_jitter_x': 0.04, 'target_jitter_y': 0.10,
          'min_separation': 0.10}


def _key(pose):
    values = list(map(float, pose))
    if values[3] < 0:
        values[3:7] = [-value for value in values[3:7]]
    return tuple(round(value, 8) for value in values)


def validate(development: Path, test: Path) -> dict[str, int]:
    keys_by_role = {}
    for role, path in (('development', development), ('test', test)):
        name, seed, count = EXPECTED[role]
        if path.name != name:
            raise ValueError(f'{role}: expected file {name}')
        try:
            data = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f'{role}: invalid JSON: {exc}') from exc
        generator = data.get('generator', {})
        if data.get('name') != name.removesuffix('.json'):
            raise ValueError(f'{role}: dataset name mismatch')
        if generator.get('seed') != seed or generator.get('n') != count:
            raise ValueError(f'{role}: reserved seed or pose count mismatch')
        for key, expected in RANGES.items():
            value = generator.get(key)
            if not isinstance(value, (int, float)) or not math.isclose(value, expected, abs_tol=1e-12):
                raise ValueError(f'{role}: {key}={value!r}, expected {expected}')
        poses = data.get('poses')
        if not isinstance(poses, list) or len(poses) != count:
            raise ValueError(f'{role}: expected {count} poses')
        keys = set()
        for index, pose in enumerate(poses):
            if (not isinstance(pose, list) or len(pose) != 9
                    or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in pose)):
                raise ValueError(f'{role}: pose {index} must contain nine finite values')
            x, y, z, qw, qx, qy, qz, tx, ty = map(float, pose)
            if not math.isclose(z, 0.02, abs_tol=1e-8):
                raise ValueError(f'{role}: pose {index} has unexpected cube height')
            if abs(x - 0.20) > 0.05 + 1e-5 or abs(y - 0.50) > 0.10 + 1e-5:
                raise ValueError(f'{role}: pose {index} movable cube outside declared bounds')
            if abs(tx - 0.08) > 0.04 + 1e-5 or abs(ty - 0.50) > 0.10 + 1e-5:
                raise ValueError(f'{role}: pose {index} target outside declared bounds')
            if not math.isclose(math.sqrt(qw*qw + qx*qx + qy*qy + qz*qz), 1.0, abs_tol=1e-5):
                raise ValueError(f'{role}: pose {index} quaternion is not unit length')
            yaw = 2.0 * math.atan2(qz, qw)
            if abs(yaw) > RANGES['yaw_half_range_rad'] + 1e-5:
                raise ValueError(f'{role}: pose {index} yaw outside +/-45 degrees')
            if math.hypot(x - tx, y - ty) < RANGES['min_separation'] - 1e-5:
                raise ValueError(f'{role}: pose {index} violates minimum separation')
            key = _key(pose)
            if key in keys:
                raise ValueError(f'{role}: duplicate pose {index}')
            keys.add(key)
        keys_by_role[role] = keys
    overlap = keys_by_role['development'] & keys_by_role['test']
    if overlap:
        raise ValueError(f'development/test overlap: {len(overlap)} poses')
    return {role: len(keys) for role, keys in keys_by_role.items()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--development', type=Path, required=True)
    parser.add_argument('--test', type=Path, required=True)
    args = parser.parse_args(argv)
    result = validate(args.development, args.test)
    print(f'ACTOR_LR_RAMP400_EVAL_SETS=PASS development={result["development"]} test={result["test"]}')


if __name__ == '__main__':
    main()
