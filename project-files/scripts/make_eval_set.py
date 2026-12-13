"""Generate the fixed held-out set of cube start poses used to evaluate every run.

The set is drawn once from the same ranges the randomised training configs use, but
from its own seed, and then committed. Every run, baseline and ablation is scored on
exactly these poses, so success rates are comparable across experiments.

    python project-files/scripts/make_eval_set.py            # refuses to overwrite
    python project-files/scripts/make_eval_set.py --name eval_set_v2 --seed 7
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_FILES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_FILES))
import dataclasses  # noqa: E402
from environments.stacking_env import StackConfig, sample_start  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--name', default='eval_set_v1')
    parser.add_argument('--seed', type=int, default=20261116)
    parser.add_argument('--n', type=int, default=20)
    parser.add_argument('--jitter-x', type=float, default=0.05)
    parser.add_argument('--jitter-y', type=float, default=0.10)
    parser.add_argument('--yaw', type=float, default=0.785)
    parser.add_argument('--target-jitter-x', type=float, default=0.0,
                        help='random target-cube half-range; nonzero writes 9-value poses')
    parser.add_argument('--target-jitter-y', type=float, default=0.0)
    parser.add_argument('--min-separation', type=float, default=0.10)
    parser.add_argument('--created', default=None,
                        help='override the informational creation date (YYYY-MM-DD) for reproducible artifacts')
    args = parser.parse_args()
    if args.n <= 0 or min(args.jitter_x, args.jitter_y, args.yaw) < 0:
        parser.error('n must be positive and jitter/yaw ranges must be nonnegative')
    if not args.name or Path(args.name).name != args.name:
        parser.error('name must be a filename, not a path')

    out = PROJECT_FILES / 'evaluation' / f'{args.name}.json'
    if out.exists():
        print(f'{out} already exists. The evaluation set is meant to stay fixed; '
              f'pick a new --name instead of overwriting it.')
        return 1

    cfg = StackConfig()
    rng = np.random.default_rng(args.seed)
    poses = []
    random_target = args.target_jitter_x > 0 or args.target_jitter_y > 0
    if random_target:
        sampler = dataclasses.replace(
            cfg, spawn_xy_jitter=(args.jitter_x, args.jitter_y), spawn_yaw_jitter=args.yaw,
            target_xy_jitter=(args.target_jitter_x, args.target_jitter_y),
            min_cube_separation=args.min_separation)
        for _ in range(args.n):
            s = sample_start(sampler, rng)
            poses.append([round(float(s[0]), 5), round(float(s[1]), 5), cfg.movable_xyz[2],
                          round(float(s[3]), 6), 0.0, 0.0, round(float(s[6]), 6),
                          round(float(s[7]), 5), round(float(s[8]), 5)])
    for _ in range(0 if random_target else args.n):
        x = cfg.movable_xyz[0] + rng.uniform(-args.jitter_x, args.jitter_x)
        y = cfg.movable_xyz[1] + rng.uniform(-args.jitter_y, args.jitter_y)
        yaw = rng.uniform(-args.yaw, args.yaw)
        poses.append([round(float(x), 5), round(float(y), 5), cfg.movable_xyz[2],
                      round(float(np.cos(yaw / 2)), 6), 0.0, 0.0,
                      round(float(np.sin(yaw / 2)), 6)])
    description = ('Held-out movable- and target-cube start poses (x, y, z, qw, qx, qy, qz, '
                   'target_x, target_y).' if random_target else
                   'Held-out movable-cube start poses (x, y, z, qw, qx, qy, qz). '
                   'Target cube is fixed at StackConfig.target_xyz.')
    payload = {
        'name': args.name,
        'created': args.created or datetime.date.today().isoformat(),
        'description': description,
        'generator': {'seed': args.seed, 'n': args.n, 'centre_xyz': list(cfg.movable_xyz),
                      'jitter_x': args.jitter_x, 'jitter_y': args.jitter_y,
                      'yaw_half_range_rad': args.yaw,
                      'target_jitter_x': args.target_jitter_x, 'target_jitter_y': args.target_jitter_y,
                      'min_separation': args.min_separation if random_target else None,
                      'pose_format': ('x, y, z, qw, qx, qy, qz, target_x, target_y' if random_target
                                      else 'x, y, z, qw, qx, qy, qz')},
        'geometry': {'cube_edge': cfg.cube_edge, 'table_z': cfg.table_z,
                     'target_xyz': list(cfg.target_xyz)},
        'nominal_pose': [*cfg.movable_xyz, 1.0, 0.0, 0.0, 0.0],
        'poses': poses,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w', encoding='utf-8') as handle:
        json.dump(payload, handle, indent=2)
        handle.write('\n')
    print(f'wrote {len(poses)} poses to {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
