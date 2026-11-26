"""Validate the fresh zero-yaw locked test set for the PPO retention diagnostic."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

PROJECT_FILES = Path(__file__).resolve().parents[1]
EVAL_PATH = PROJECT_FILES / 'evaluation' / 'stack_test_both_retention_v1.json'


def main() -> int:
    if not EVAL_PATH.is_file():
        raise FileNotFoundError(EVAL_PATH)
    data = json.loads(EVAL_PATH.read_text(encoding='utf-8'))
    poses = np.asarray(data.get('poses'), dtype=np.float64)
    generator = data.get('generator', {})
    expected = {'seed': 20261207, 'n': 200, 'jitter_x': 0.05, 'jitter_y': 0.10,
                'yaw_half_range_rad': 0.0, 'target_jitter_x': 0.04,
                'target_jitter_y': 0.10, 'min_separation': 0.10}
    for key, value in expected.items():
        if generator.get(key) != value:
            raise ValueError(f'Unexpected generator.{key}: {generator.get(key)!r}; expected {value!r}')
    if poses.shape != (200, 9) or not np.isfinite(poses).all():
        raise ValueError(f'Expected 200 finite 9-value movable/target poses, got {poses.shape}')
    if not np.allclose(np.linalg.norm(poses[:, 3:7], axis=1), 1.0, atol=1e-5):
        raise ValueError('Pose quaternions are not normalized')
    if (not np.allclose(poses[:, 3], 1.0, atol=1e-8)
            or not np.allclose(poses[:, 4:7], 0.0, atol=1e-8)):
        raise ValueError('Expected all movable cubes to have zero yaw')
    movable = poses[:, :2]
    target = poses[:, 7:9]
    if (np.any(np.abs(movable[:, 0] - 0.20) > 0.05 + 1e-5)
            or np.any(np.abs(movable[:, 1] - 0.50) > 0.10 + 1e-5)):
        raise ValueError('Movable cube lies outside the training position ranges')
    if (np.any(np.abs(target[:, 0] - 0.08) > 0.04 + 1e-5)
            or np.any(np.abs(target[:, 1] - 0.50) > 0.10 + 1e-5)):
        raise ValueError('Target cube lies outside the training position ranges')
    separation = np.linalg.norm(movable - target, axis=1)
    if np.any(separation < 0.10 - 1e-5):
        raise ValueError('A pose violates the 10 cm minimum cube separation')
    print(f'VALID_RETENTION_TEST={EVAL_PATH} POSES={len(poses)} '
          f'MIN_SEPARATION={separation.min():.5f}')
    return 0


if __name__ == '__main__':
    main()
