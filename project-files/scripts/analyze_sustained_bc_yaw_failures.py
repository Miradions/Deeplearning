"""Retrospective descriptive alignment of sustained-BC outcomes to archived test poses."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def _bin(abs_degrees: float) -> str:
    if abs_degrees <= 15:
        return '0-15deg'
    if abs_degrees <= 30:
        return '15-30deg'
    return '30-45deg'


def analyze(eval_dir: Path, eval_set: Path) -> dict:
    poses = json.loads(eval_set.read_text(encoding='utf-8'))['poses']
    set_hash = hashlib.sha256(eval_set.read_bytes()).hexdigest()
    summary = json.loads((eval_dir / 'summary.json').read_text(encoding='utf-8'))
    if summary.get('eval_set_sha256') != set_hash or summary.get('checkpoint') != 'final':
        raise ValueError('Archived summary does not match the saved pose-set digest/final checkpoint label')
    grouped = defaultdict(lambda: {'episodes': 0, 'successes': 0, 'failures': 0,
                                   'failed_indices': [], 'failure_max_stage': Counter(),
                                   'failure_reasons': Counter(), 'failure_steps': Counter(),
                                   'abs_dx': [], 'abs_dy': [], 'abs_target_dx': [], 'abs_target_dy': []})
    failed_by_pose = defaultdict(list)
    observed_record_keys = set()
    total_failures = 0
    per_seed = {}
    for seed in range(3):
        payload = json.loads((eval_dir / f'sustained_s{seed}.json').read_text(encoding='utf-8'))
        if Path(payload.get('eval_set', '')).name != eval_set.name:
            raise ValueError(f'seed {seed}: episode file references a different pose set')
        episodes = payload['episodes']
        if len(episodes) != len(poses):
            raise ValueError(f'seed {seed}: episode count does not match archived pose set')
        failures = []
        for index, (pose, episode) in enumerate(zip(poses, episodes)):
            x, y, _, qw, qx, qy, qz, tx, ty = map(float, pose)
            # The saved test quaternions encode yaw as a pure Z rotation.
            yaw = math.degrees(2 * math.atan2(qz, qw))
            if abs(float(episode['start_xy'][0]) - x) > 1e-6 or abs(float(episode['start_xy'][1]) - y) > 1e-6:
                raise ValueError(f'seed {seed} episode {index} is not aligned with pose index')
            observed_record_keys.update(episode)
            key = _bin(abs(yaw))
            row = grouped[key]
            row['episodes'] += 1
            row['successes'] += int(bool(episode['success']))
            row['failures'] += int(not bool(episode['success']))
            if not episode['success']:
                total_failures += 1
                failed_by_pose[index].append(seed)
                failures.append(index)
                row['failed_indices'].append({'seed': seed, 'pose_index': index,
                                              'signed_yaw_deg': yaw,
                                              'abs_yaw_deg': abs(yaw),
                                              'movable_x_offset_cm': (x - 0.20) * 100,
                                              'movable_y_offset_cm': (y - 0.50) * 100,
                                              'target_x_offset_cm': (tx - 0.08) * 100,
                                              'target_y_offset_cm': (ty - 0.50) * 100,
                                              'max_stage': episode.get('max_stage'),
                                              'failure': episode.get('failure'),
                                              'steps': episode.get('steps')})
                row['failure_max_stage'][str(episode.get('max_stage'))] += 1
                row['failure_reasons'][str(episode.get('failure'))] += 1
                row['failure_steps'][str(episode.get('steps'))] += 1
                row['abs_dx'].append(abs(x - 0.20) * 100)
                row['abs_dy'].append(abs(y - 0.50) * 100)
                row['abs_target_dx'].append(abs(tx - 0.08) * 100)
                row['abs_target_dy'].append(abs(ty - 0.50) * 100)
        per_seed[str(seed)] = {'failures': len(failures), 'failed_pose_indices': failures}

    result_bins = {}
    for key in ('0-15deg', '15-30deg', '30-45deg'):
        row = grouped[key]
        failed_rows = row['failed_indices']
        def mean_or_none(name):
            values = row[name]
            return sum(values) / len(values) if values else None
        result_bins[key] = {
            'episodes_across_three_seeds': row['episodes'],
            'successes': row['successes'], 'failures': row['failures'],
            'failure_rate': row['failures'] / row['episodes'] if row['episodes'] else None,
            'maximum_stage_counts_among_failures': dict(row['failure_max_stage']),
            'archived_failure_reason_counts': dict(row['failure_reasons']),
            'episode_step_counts_among_failures': dict(row['failure_steps']),
            'mean_absolute_movable_x_offset_cm_among_failures': mean_or_none('abs_dx'),
            'mean_absolute_movable_y_offset_cm_among_failures': mean_or_none('abs_dy'),
            'mean_absolute_target_x_offset_cm_among_failures': mean_or_none('abs_target_dx'),
            'mean_absolute_target_y_offset_cm_among_failures': mean_or_none('abs_target_dy'),
            'failed_episode_rows': failed_rows,
        }
    return {
        'analysis_type': 'retrospective descriptive; not a preregistered comparison',
        'pose_set': str(eval_set),
        'pose_set_sha256': set_hash,
        'episodes': len(poses) * 3,
        'seed_episode_failures': total_failures,
        'unique_pose_indices_failed_by_at_least_one_seed': len(failed_by_pose),
        'per_seed': per_seed,
        'by_absolute_yaw_bin': result_bins,
        'terminal_predicates': {
            'archived_episode_keys': sorted(observed_record_keys),
            'available': ['success', 'max_stage', 'failure', 'steps', 'final_xy_error', 'final_cube_height'],
            'unavailable': ['cube_supported_by_target', 'xy_threshold_pass', 'z_threshold_pass',
                            'tilt_threshold_pass', 'linear_speed_threshold_pass',
                            'angular_speed_threshold_pass', 'gripper_open_threshold_pass',
                            'robot_clearance_pass'],
            'note': 'Per-predicate terminal states were not archived; overall success cannot be decomposed into individual terminal predicates.',
        },
        'interpretation_limit': 'Three trained policies reuse the same 200 poses; seed-episode failures are repeated observations, not independent unique contexts or evidence that yaw caused failure.',
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--eval-dir', type=Path, default=Path('results/sustained-bc-locked-test-63006617'))
    parser.add_argument('--eval-set', type=Path, default=Path('project-files/evaluation/stack_test_both_sustained_bc_v1.json'))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    result = analyze(args.eval_dir, args.eval_set)
    output = args.output or args.eval_dir / 'yaw-failure-analysis.json'
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({key: {'episodes': value['episodes_across_three_seeds'],
                            'failures': value['failures'],
                            'failure_rate': value['failure_rate'],
                            'max_stage': value['maximum_stage_counts_among_failures']}
                      for key, value in result['by_absolute_yaw_bin'].items()}, indent=2))
    print(f'SUSTAINED_BC_YAW_FAILURE_ANALYSIS=PASS output={output}')


if __name__ == '__main__':
    main()
