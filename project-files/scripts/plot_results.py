"""Export learning curves, seed variation, throughput figures and a Markdown results report."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
METRICS = ('success_rate', 'mean_return', 'grasp_rate', 'mean_max_stage')


def read_run(path: Path):
    """Read artifacts without loading simulator code or a model pickle."""
    config = yaml.safe_load((path / 'config.yaml').read_text(encoding='utf-8'))
    metadata = json.loads((path / 'metadata.json').read_text(encoding='utf-8'))
    summary = json.loads((path / 'summary.json').read_text(encoding='utf-8'))
    if summary['status'] not in ('complete', 'interrupted'):
        raise ValueError('run did not complete or save an interrupted checkpoint')
    points = {}
    with open(path / 'eval_log.csv', encoding='utf-8', newline='') as handle:
        for row in csv.DictReader(handle):
            point = {key: float(row[key]) for key in METRICS}
            step = int(row['timesteps'])
            if not all(np.isfinite(value) for value in point.values()):
                raise ValueError('nonfinite evaluation metric')
            points[step] = point
    if not points:
        raise ValueError('no evaluation points')
    # Match everything affecting the experiment/protocol before aggregating seeds.
    signature = {
        key: config.get(key) for key in ('name', 'env', 'ppo', 'normalize', 'train', 'eval')
    }
    signature['train'] = {key: value for key, value in config['train'].items()
                          if key not in ('seeds', 'output_dir')}
    signature['eval_hash'] = metadata['eval_sha256']
    signature['mode'] = metadata['mode']
    signature['scope'] = 'vsc' if metadata['versions'].get('slurm_job_id') else 'local'
    key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    steps = np.array(sorted(points))
    return {
        'path': path, 'key': key, 'config': config, 'metadata': metadata,
        'scope': signature['scope'], 'steps': steps,
        'metrics': {name: np.array([points[step][name] for step in steps]) for name in METRICS},
        'seed': metadata['seed'], 'started': metadata['started_utc'],
    }


def aggregate(runs):
    """Interpolate only inside shared support; never treat repeated seed runs as independent."""
    if not runs or len({run['seed'] for run in runs}) != len(runs):
        raise ValueError('Aggregation requires nonempty, distinct seeds')
    low, high = max(run['steps'][0] for run in runs), min(run['steps'][-1] for run in runs)
    if high < low:
        raise ValueError('Seeds have no shared evaluation timestep range')
    grid = np.unique(np.concatenate([run['steps'] for run in runs]))
    grid = grid[(grid >= low) & (grid <= high)]
    result = {'steps': grid, 'n': len(runs), 'mean': {}, 'std': {}}
    for name in METRICS:
        values = np.stack([np.interp(grid, run['steps'], run['metrics'][name]) for run in runs])
        result['mean'][name] = values.mean(axis=0)
        result['std'][name] = values.std(axis=0, ddof=1) if len(runs) > 1 else np.zeros(len(grid))
    return result


def export_figures(root: Path, output: Path, *, include_smoke=False, benchmarks=()):
    groups = defaultdict(dict)
    warnings = []
    for logfile in sorted(root.rglob('eval_log.csv')):
        try:
            run = read_run(logfile.parent)
            if run['config']['name'] == 'smoke' and not include_smoke:
                continue
            previous = groups[run['key']].get(run['seed'])
            if previous is None or previous['started'] < run['started']:
                groups[run['key']][run['seed']] = run
        except (ValueError, KeyError, OSError) as exc:
            warnings.append(f'{logfile.parent.name}: {exc}')
    output.mkdir(parents=True, exist_ok=True)
    report = ['# Local results review', '',
              'Figures show saved evaluation logs, not inferred or fabricated outcomes. '
              'Local smoke checks do not establish learned stacking or VSC performance.', '']
    summary_rows = []
    if groups:
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
        labels = ('Success rate', 'Mean episode return', 'Grasp rate', 'Mean maximum stage')
        for key, by_seed in sorted(groups.items()):
            runs = list(by_seed.values())
            first = runs[0]
            label = (f'{first["config"]["name"]} / {first["metadata"]["mode"]} '
                     f'[{first["scope"]}, n={len(runs)}, {key[:6]}]')
            try:
                values = aggregate(runs)
            except ValueError as exc:
                warnings.append(f'{label}: {exc}')
                continue
            for axis, metric in zip(axes.flat, METRICS):
                mean, std = values['mean'][metric], values['std'][metric]
                axis.plot(values['steps'], mean, marker='o', markersize=3, label=label)
                if values['n'] > 1:
                    lower, upper = mean - std, mean + std
                    if metric in ('success_rate', 'grasp_rate'):
                        lower, upper = np.clip(lower, 0, 1), np.clip(upper, 0, 1)
                    axis.fill_between(values['steps'], lower, upper, alpha=0.15)
            summary_rows.append({
                'experiment': first['config']['name'], 'task': first['config']['env']['task'],
                'mode': first['metadata']['mode'], 'scope': first['scope'],
                'independent_seeds': values['n'], 'last_shared_timestep': int(values['steps'][-1]),
                'mean_success_rate': float(values['mean']['success_rate'][-1]),
                'std_success_rate': float(values['std']['success_rate'][-1]) if values['n'] > 1 else None,
                'mean_return': float(values['mean']['mean_return'][-1]),
            })
        for axis, title, metric in zip(axes.flat, labels, METRICS):
            axis.set_title(title)
            axis.set_xlabel('PPO timestep counter (prior curriculum stage excluded)')
            axis.grid(alpha=0.2)
            if metric in ('success_rate', 'grasp_rate'):
                axis.set_ylim(-0.02, 1.02)
            elif metric == 'mean_max_stage':
                axis.set_ylim(0, 4.1)
        axes.flat[0].legend(fontsize=7)
        fig.suptitle('Engineering smoke checks included' if include_smoke else 'Saved policy evaluations')
        for suffix in ('png', 'svg'):
            fig.savefig(output / f'learning_curves.{suffix}', dpi=180)
        plt.close(fig)
        report += ['## Saved policy evaluations', '', '![Learning curves](learning_curves.png)', '',
                   '| Experiment | Task | Mode | Location | Seeds | Timestep | Success |',
                   '| --- | --- | --- | --- | ---: | ---: | ---: |']
        for row in summary_rows:
            report.append(f'| {row["experiment"]} | {row["task"]} | {row["mode"]} | '
                          f'{row["scope"]} | {row["independent_seeds"]} | '
                          f'{row["last_shared_timestep"]} | {row["mean_success_rate"]:.1%} |')
        report += ['', 'Bands show ±1 sample standard deviation across independent seeds. '
                   'A single seed gets no uncertainty band. The latest run of a repeated seed '
                   'is retained, and interpolation stays inside shared measured support. '
                   'Returns are task-specific; compare matching task/reward protocols. '
                   'Curriculum pretraining must be counted separately for total-budget comparisons.', '']
        with open(output / 'summary.csv', 'w', encoding='utf-8', newline='') as handle:
            if summary_rows:
                writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
                writer.writeheader()
                writer.writerows(summary_rows)
    else:
        report += ['No eligible training results yet. Use `--include-smoke` only to inspect '
                   'engineering checks, or copy completed VSC run directories under the results root.', '']
    if benchmarks:
        fig, axis = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
        all_counts = set()
        report += ['## Simulation throughput', '',
                   'These measurements exclude startup, policy inference and rendering. '
                   'One worker uses DummyVecEnv; multiple workers use spawned SubprocVecEnv.', '',
                   '| Dataset | Location | Workers | Mean transitions/s | Repeats |',
                   '| --- | --- | ---: | ---: | ---: |']
        for path in benchmarks:
            data = json.loads(path.read_text(encoding='utf-8'))
            if data.get('kind') != 'simulation_throughput':
                raise ValueError(f'Not a simulation throughput dataset: {path}')
            measurements = defaultdict(list)
            for row in data['results']:
                measurements[row['workers']].append(row['steps_per_second'])
            counts = sorted(measurements)
            all_counts.update(counts)
            means = [np.mean(measurements[n]) for n in counts]
            errors = [np.std(measurements[n], ddof=1) if len(measurements[n]) > 1 else 0 for n in counts]
            axis.errorbar(counts, means, yerr=errors, marker='o', capsize=4,
                          label=f'{path.stem} [{data["scope"]}]')
            for n, mean in zip(counts, means):
                report.append(f'| {path.stem} | {data["scope"]} | {n} | {mean:.1f} | {len(measurements[n])} |')
        axis.set_xlabel('Simulation workers')
        axis.set_ylabel('Aggregate transitions per second')
        axis.set_xticks(sorted(all_counts))
        axis.set_ylim(bottom=0)
        axis.set_title('Simulation throughput; bars show ±1 sample standard deviation')
        axis.grid(alpha=0.2)
        axis.legend(fontsize=7)
        for suffix in ('png', 'svg'):
            fig.savefig(output / f'throughput.{suffix}', dpi=180)
        plt.close(fig)
        report += ['', '![Throughput](throughput.png)', '']
    if warnings:
        report += ['## Skipped or incompatible data', '', *[f'- {item}' for item in warnings], '']
    (output / 'report.md').write_text('\n'.join(report), encoding='utf-8')
    print(f'Saved report and figures in {output}')
    return summary_rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=REPO_ROOT / 'runs')
    parser.add_argument('--output', type=Path, default=REPO_ROOT / 'runs/results-review')
    parser.add_argument('--include-smoke', action='store_true')
    parser.add_argument('--benchmark', type=Path, action='append', default=[])
    args = parser.parse_args(argv)
    try:
        if not args.root.is_dir():
            raise ValueError(f'Results root does not exist: {args.root}')
        export_figures(args.root, args.output, include_smoke=args.include_smoke, benchmarks=args.benchmark)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == '__main__':
    sys.exit(main())
