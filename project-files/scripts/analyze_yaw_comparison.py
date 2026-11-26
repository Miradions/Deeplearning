"""Summarize matched final-test outcomes and development stability for yaw/control runs."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT_FILES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_FILES))
from agents.common import write_json  # noqa: E402
from agents.train_ppo import repo_path  # noqa: E402
from scripts.evaluate_final_test import exact_mcnemar, wilson  # noqa: E402


def longest_zero_streak(rows, ramp_end):
    streak = longest = 0
    for row in rows:
        if int(float(row['timesteps'])) <= ramp_end:
            continue
        if float(row['success_rate']) == 0.0:
            streak += 1
            longest = max(longest, streak)
        else:
            streak = 0
    return longest


def analyze(eval_dir, runs, output, ramp_end=409600):
    eval_dir, output = repo_path(eval_dir), repo_path(output)
    labels = [label for label, _ in runs]
    required = {f'{arm}_seed{seed}' for arm in ('yaw', 'zero') for seed in range(3)}
    if set(labels) != required or len(labels) != len(required):
        raise ValueError(f'Expected exactly these run labels: {sorted(required)}')
    report = {'eval_dir': str(eval_dir), 'episodes_per_seed': None,
              'ramp_end_timesteps': ramp_end, 'runs': {}, 'paired_by_seed': {}}
    successes_by_label = {}
    overall = json.loads((eval_dir / 'summary.json').read_text(encoding='utf-8'))
    test_set_hash = overall['eval_set_sha256']
    for label, run_dir in runs:
        payload_path = eval_dir / f'{label}.json'
        payload = json.loads(payload_path.read_text(encoding='utf-8'))
        if Path(payload['eval_set']).name != Path(overall['eval_set']).name:
            raise ValueError('Per-run evaluation points at a different test set')
        episode_successes = [bool(row['success']) for row in payload['episodes']]
        successes_by_label[label] = episode_successes
        if report['episodes_per_seed'] is None:
            report['episodes_per_seed'] = len(episode_successes)
        elif report['episodes_per_seed'] != len(episode_successes):
            raise ValueError('Final-test episode counts differ across policies')
        with (run_dir / 'eval_log.csv').open(encoding='utf-8', newline='') as handle:
            curve = list(csv.DictReader(handle))
        if not curve:
            raise ValueError(f'{run_dir}/eval_log.csv is empty')
        final_dev = float(curve[-1]['success_rate'])
        zero_streak = longest_zero_streak(curve, ramp_end)
        report['runs'][label] = {
            'run_dir': str(run_dir),
            'test_successes': sum(episode_successes),
            'test_rate': sum(episode_successes) / len(episode_successes),
            'test_wilson95': wilson(sum(episode_successes), len(episode_successes)),
            'final_dev_rate': final_dev,
            'final_dev_successes': round(final_dev * int(curve[-1].get('episodes', 50))),
            'dev_evaluations': len(curve),
            'longest_zero_dev_streak_after_ramp': zero_streak,
            'dev_stability_pass': zero_streak <= 2,
        }
    report['eval_set_sha256'] = test_set_hash

    pooled_yaw, pooled_zero = [], []
    for seed in range(3):
        yaw = successes_by_label[f'yaw_seed{seed}']
        zero = successes_by_label[f'zero_seed{seed}']
        only_yaw = sum(a and not b for a, b in zip(yaw, zero))
        only_zero = sum(b and not a for a, b in zip(yaw, zero))
        report['paired_by_seed'][str(seed)] = {
            'yaw_rate': sum(yaw) / len(yaw), 'zero_yaw_rate': sum(zero) / len(zero),
            'difference': (sum(yaw) - sum(zero)) / len(yaw),
            'only_yaw': only_yaw, 'only_zero_yaw': only_zero,
            'exact_mcnemar_p': exact_mcnemar(only_yaw, only_zero),
        }
        pooled_yaw.extend(yaw)
        pooled_zero.extend(zero)
    only_yaw = sum(a and not b for a, b in zip(pooled_yaw, pooled_zero))
    only_zero = sum(b and not a for a, b in zip(pooled_yaw, pooled_zero))
    report['pooled_paired'] = {
        'yaw_successes': sum(pooled_yaw), 'zero_yaw_successes': sum(pooled_zero),
        'episodes_per_arm': len(pooled_yaw),
        'yaw_rate': sum(pooled_yaw) / len(pooled_yaw),
        'zero_yaw_rate': sum(pooled_zero) / len(pooled_zero),
        'yaw_wilson95': wilson(sum(pooled_yaw), len(pooled_yaw)),
        'zero_yaw_wilson95': wilson(sum(pooled_zero), len(pooled_zero)),
        'only_yaw': only_yaw, 'only_zero_yaw': only_zero,
        'exact_mcnemar_p': exact_mcnemar(only_yaw, only_zero),
        'consistent_yaw_gain': all(row['difference'] > 0 for row in report['paired_by_seed'].values())
                               and exact_mcnemar(only_yaw, only_zero) < 0.05,
    }
    report['criteria'] = {}
    for arm in ('yaw', 'zero'):
        rows = [report['runs'][f'{arm}_seed{seed}'] for seed in range(3)]
        report['criteria'][arm] = {
            'final_dev_seeds_at_least_80pct': sum(row['final_dev_rate'] >= 0.80 for row in rows),
            'final_test_seeds_at_least_80pct': sum(row['test_rate'] >= 0.80 for row in rows),
            'stable_seeds': sum(row['dev_stability_pass'] for row in rows),
            'arm_pass': sum(row['final_dev_rate'] >= 0.80 for row in rows) >= 2
                        and sum(row['test_rate'] >= 0.80 for row in rows) >= 2
                        and sum(row['dev_stability_pass'] for row in rows) >= 2,
        }
    write_json(output, report)
    print(json.dumps(report, indent=2), flush=True)
    print(f'YAW_COMPARISON_SUMMARY={output}', flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--eval-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('runs', nargs='+', metavar='LABEL=RUN_DIR')
    args = parser.parse_args()
    runs = []
    for item in args.runs:
        label, separator, path = item.partition('=')
        if not separator or not label or not path:
            parser.error(f'Bad run argument {item!r}; use LABEL=RUN_DIR')
        runs.append((label, repo_path(path)))
    analyze(args.eval_dir, runs, args.output)


if __name__ == '__main__':
    main()
