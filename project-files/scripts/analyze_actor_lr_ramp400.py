"""Apply the preregistered absolute-step recovery and final-retention rules."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'project-files'))
from agents.statistics import exact_mcnemar, wilson  # noqa: E402

FINAL_STEP = 5_120_000
EVAL_STEPS = [*range(50_000, 5_100_001, 50_000), FINAL_STEP]
LABELS = {f'{arm}_s{seed}' for arm in ('ramp400', 'sustained') for seed in range(3)}


def _read_curve(run: Path, label: str) -> list[dict]:
    with (run / 'eval_log.csv').open(encoding='utf-8', newline='') as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f'{label}: empty eval_log.csv')
    try:
        steps = [int(float(row['timesteps'])) for row in rows]
        rates = [float(row['success_rate']) for row in rows]
    except (KeyError, ValueError) as exc:
        raise ValueError(f'{label}: invalid eval_log.csv columns') from exc
    if steps != EVAL_STEPS or any(not 0 <= rate <= 1 for rate in rates):
        raise ValueError(f'{label}: eval_log.csv differs from absolute 50k schedule plus 5.12M final row')
    return rows


def longest_zero_streak(rows: list[dict], after_step: int) -> int:
    longest = current = 0
    for row in rows:
        if int(float(row['timesteps'])) <= after_step:
            continue
        if float(row['success_rate']) == 0:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def analyze(eval_dir: Path, eval_set: Path, development_dir: Path, development_set: Path,
            runs: list[tuple[str, Path]]) -> dict:
    eval_dir, eval_set, development_dir, development_set = map(
        Path.resolve, (eval_dir, eval_set, development_dir, development_set))
    by_label = dict(runs)
    if set(by_label) != LABELS or len(runs) != len(LABELS):
        raise ValueError(f'Expected exactly six curve labels: {sorted(LABELS)}')
    expected_hash = hashlib.sha256(eval_set.read_bytes()).hexdigest()
    summary = json.loads((eval_dir / 'summary.json').read_text(encoding='utf-8'))
    if summary.get('eval_set_sha256') != expected_hash or summary.get('checkpoint') != 'final':
        raise ValueError('Locked evaluation summary does not match the committed set/final-checkpoint rule')
    curves = {label: _read_curve(run, label) for label, run in runs}
    baseline_steps = [int(float(row['timesteps'])) for row in curves['sustained_s0']]
    if any([int(float(row['timesteps'])) for row in rows] != baseline_steps for rows in curves.values()):
        raise ValueError('Matched training curves do not share identical absolute evaluation timesteps')

    analysis = {'eval_set_sha256': expected_hash, 'checkpoint': 'final',
                'absolute_evaluation_steps': EVAL_STEPS,
                'criteria': {}, 'by_seed': {}, 'final_test': {},
                'training_curve_artifact': 'per-run eval_log.csv; timestamps are callback absolute environment steps'}
    minima, recoveries, stability = {}, {}, {}
    for seed in range(3):
        label_t, label_c = f'ramp400_s{seed}', f'sustained_s{seed}'
        seed_report = {}
        for arm, label in (('ramp400', label_t), ('sustained', label_c)):
            rows = curves[label]
            early = [float(row['success_rate']) for row in rows
                     if 204_800 <= int(float(row['timesteps'])) <= 614_400]
            if not early:
                raise ValueError(f'{label}: no scheduled evaluations in the preregistered collapse window')
            event = next((int(float(row['timesteps'])) for row in rows
                          if int(float(row['timesteps'])) > 204_800
                          and float(row['success_rate']) >= 0.80), None)
            measured = event if event is not None else FINAL_STEP
            streak = longest_zero_streak(rows, 1_024_000)
            seed_report[arm] = {
                'early_window_min_success_rate': min(early),
                'early_window_min_successes_out_of_50': round(min(early) * 50),
                'first_recovery_ge_80_percent_step': event,
                'recovery_time_censored_at_budget': event is None,
                'recovery_time_for_preregistered_paired_comparison': measured,
                'longest_zero_success_streak_strictly_after_1024000': streak,
                'stability_seed_pass': streak <= 2,
            }
            minima[(arm, seed)] = min(early)
            recoveries[(arm, seed)] = measured
            stability[(arm, seed)] = streak
        diff = seed_report['ramp400']['early_window_min_success_rate'] - seed_report['sustained']['early_window_min_success_rate']
        control_time = recoveries[('sustained', seed)]
        treatment_time = recoveries[('ramp400', seed)]
        relative_improvement = (control_time - treatment_time) / control_time if control_time else 0.0
        seed_report['paired'] = {
            'early_minimum_gain': diff,
            'collapse_reduction_seed_pass': diff >= 0.20,
            'recovery_time_gain_fraction': relative_improvement,
            'recovery_seed_pass': recoveries[('ramp400', seed)] < FINAL_STEP
                                     and relative_improvement >= 0.20,
        }
        analysis['by_seed'][str(seed)] = seed_report

    collapse_passes = sum(analysis['by_seed'][str(s)]['paired']['collapse_reduction_seed_pass'] for s in range(3))
    severe = sum(minima[('ramp400', s)] <= 0.10 for s in range(3))
    ratios = [recoveries[('ramp400', s)] / recoveries[('sustained', s)] for s in range(3)]
    recovery_passes = sum(analysis['by_seed'][str(s)]['paired']['recovery_seed_pass'] for s in range(3))
    median_ratio = sorted(ratios)[1]
    stable_count = sum(stability[('ramp400', s)] <= 2 for s in range(3))
    analysis['criteria']['initial_collapse'] = {
        'seed_gains_at_least_20_percentage_points': collapse_passes,
        'material_reduction_pass': collapse_passes >= 2,
        'seeds_with_minimum_at_most_10_percent': severe,
        'severe_collapse_persists': severe >= 2,
    }
    analysis['criteria']['recovery'] = {
        'seeds_recovered_at_least_20_percent_earlier': recovery_passes,
        'median_treatment_to_control_censored_time_ratio': median_ratio,
        'faster_recovery_pass': recovery_passes >= 2 and median_ratio <= 0.80,
        'censoring_note': 'Not-reached events are right-censored at 5,120,000 and represented by that budget for preregistered paired ratios.',
    }
    analysis['criteria']['training_stability'] = {
        'ramp400_seeds_with_zero_streak_at_most_two': stable_count,
        'stability_pass': stable_count >= 2,
        'common_window': 'strictly after 1,024,000 through 5,120,000 absolute steps',
    }

    dev_summary = json.loads((development_dir / 'summary.json').read_text(encoding='utf-8'))
    dev_hash = hashlib.sha256(development_set.read_bytes()).hexdigest()
    if dev_summary.get('eval_set_sha256') != dev_hash or dev_summary.get('checkpoint') != 'final':
        raise ValueError('Development final-evaluation archive does not match the committed set')
    analysis['development_final_descriptive'] = {
        label: {'successes': dev_summary['runs'][label]['successes'],
                'episodes': dev_summary['episodes'], 'rate': dev_summary['runs'][label]['rate']}
        for label in sorted(LABELS)
    }

    successes = {}
    for seed in range(3):
        row = {}
        for arm in ('ramp400', 'sustained'):
            label = f'{arm}_s{seed}'
            path = eval_dir / f'{label}.json'
            payload = json.loads(path.read_text(encoding='utf-8'))
            if Path(payload.get('eval_set', '')).resolve() != eval_set:
                raise ValueError(f'{label}: episode file points at a different evaluation set')
            episodes = payload.get('episodes')
            if not isinstance(episodes, list) or len(episodes) != 200 or any(type(e.get('success')) is not bool for e in episodes):
                raise ValueError(f'{label}: expected exactly 200 Boolean episode outcomes')
            outcomes = [episode['success'] for episode in episodes]
            successes[label] = outcomes
            row[arm] = {'successes': sum(outcomes), 'rate': sum(outcomes) / 200,
                        'wilson95': wilson(sum(outcomes), 200)}
        treatment = successes[f'ramp400_s{seed}']
        control = successes[f'sustained_s{seed}']
        only_t = sum(t and not c for t, c in zip(treatment, control))
        only_c = sum(c and not t for t, c in zip(treatment, control))
        gain = row['ramp400']['rate'] - row['sustained']['rate']
        row['paired'] = {'only_ramp400': only_t, 'only_sustained': only_c,
                         'exact_mcnemar_p': exact_mcnemar(only_t, only_c),
                         'rate_difference': gain,
                         'retention_seed_pass': gain >= -0.10}
        analysis['final_test'][str(seed)] = row
    retention_count = sum(analysis['final_test'][str(s)]['ramp400']['rate'] >= 0.80 for s in range(3))
    retention_pairs = sum(analysis['final_test'][str(s)]['paired']['retention_seed_pass'] for s in range(3))
    analysis['criteria']['final_performance_retention'] = {
        'ramp400_seeds_at_least_80_percent': retention_count,
        'matched_seeds_no_more_than_10pp_below_control': retention_pairs,
        'retention_pass': retention_count >= 2 and retention_pairs == 3,
    }
    analysis['supported_for_adoption'] = all((
        analysis['criteria']['initial_collapse']['material_reduction_pass'],
        analysis['criteria']['recovery']['faster_recovery_pass'],
        analysis['criteria']['training_stability']['stability_pass'],
        analysis['criteria']['final_performance_retention']['retention_pass'],
    ))
    return analysis


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--eval-dir', type=Path, required=True)
    parser.add_argument('--eval-set', type=Path, required=True)
    parser.add_argument('--development-dir', type=Path, required=True)
    parser.add_argument('--development-set', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('curves', nargs='+', metavar='LABEL=RUN_DIR')
    args = parser.parse_args(argv)
    runs = []
    for item in args.curves:
        label, sep, path = item.partition('=')
        if not sep or not label or not path:
            parser.error(f'Bad curve argument {item!r}; use LABEL=RUN_DIR')
        runs.append((label, Path(path)))
    report = analyze(args.eval_dir, args.eval_set, args.development_dir, args.development_set, runs)
    out = args.output or args.eval_dir / 'actor-lr-ramp400-analysis.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    curve_path = args.eval_dir / 'training-curves.csv'
    with curve_path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['arm', 'seed', 'timesteps', 'success_rate', 'episodes'])
        writer.writeheader()
        for label, run in sorted(runs, key=lambda item: (item[0].split('_s')[0], item[0])):
            arm, seed = label.rsplit('_s', 1)
            for point in _read_curve(run, label):
                writer.writerow({'arm': arm, 'seed': int(seed),
                                 'timesteps': int(float(point['timesteps'])),
                                 'success_rate': float(point['success_rate']),
                                 'episodes': int(float(point.get('episodes', 50)))})
    report['training_curves_csv'] = str(curve_path)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({'criteria': report['criteria'], 'supported_for_adoption': report['supported_for_adoption']}, indent=2))
    print(f'ACTOR_LR_RAMP400_ANALYSIS=PASS output={out}')


if __name__ == '__main__':
    main()
