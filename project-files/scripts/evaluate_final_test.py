"""Score final checkpoints of several runs on one fixed pose set and compare them per pose.

    python project-files/scripts/evaluate_final_test.py --eval-set SET.json --output-dir DIR \
        ppo_bc_s0=RUN_DIR ppo_bc_s1=RUN_DIR ... pure_ppo_s0=RUN_DIR ...

Final checkpoints only (no best-checkpoint selection). Normalizers are frozen. Writes one
per-run JSON with per-pose records plus ``summary.json`` with Wilson 95% intervals,
success by closing-axis (Y) offset band, and pairwise exact McNemar tests on the same
poses. Refuses to write into an existing output directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

PROJECT_FILES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_FILES))
from agents.evaluate import evaluate_run  # noqa: E402
from agents.common import write_json  # noqa: E402
from agents.train_ppo import repo_path  # noqa: E402

Y_BANDS = ((0.0, 0.015), (0.015, 0.03), (0.03, 0.05), (0.05, 0.08), (0.08, 1.0))


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [max(0.0, centre - half), min(1.0, centre + half)]


def exact_mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--eval-set', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('runs', nargs='+', metavar='LABEL=RUN_DIR')
    args = parser.parse_args(argv)
    runs = []
    for item in args.runs:
        label, _, path = item.partition('=')
        if not label or not path or not label.replace('_', '').isalnum():
            parser.error(f'Bad run argument {item!r}; use LABEL=RUN_DIR')
        runs.append((label, Path(path)))
    if len({label for label, _ in runs}) != len(runs):
        parser.error('Run labels must be unique')
    out = repo_path(args.output_dir)
    out.mkdir(parents=True, exist_ok=False)
    eval_path = repo_path(args.eval_set)
    poses = json.loads(eval_path.read_text(encoding='utf-8'))['poses']
    centre_y = 0.5
    results = {}
    for label, run_dir in runs:
        print(f'=== {label} {run_dir}', flush=True)
        payload = evaluate_run(run_dir, best=False, eval_set=eval_path, output=out / f'{label}.json')
        results[label] = [bool(e['success']) for e in payload['episodes']]
    summary = {'eval_set': str(eval_path), 'eval_set_sha256': hashlib.sha256(eval_path.read_bytes()).hexdigest(),
               'episodes': len(poses), 'checkpoint': 'final', 'runs': {}, 'pairwise': {}}
    for label, run_dir in runs:
        s = results[label]
        k = sum(s)
        bands = {}
        for lo, hi in Y_BANDS:
            idx = [i for i, p in enumerate(poses) if lo <= abs(p[1] - centre_y) < hi]
            if not idx:
                continue
            upper = f'{hi*100:g}cm' if hi < 1.0 else 'plus_cm'
            bands[f'abs_dy_{lo*100:g}_{upper}'] = [sum(s[i] for i in idx), len(idx)]
        summary['runs'][label] = {'run_dir': str(run_dir), 'successes': k, 'rate': k / len(s),
                                  'wilson95': wilson(k, len(s)), 'by_closing_axis_offset': bands}
        print(f'{label}: {k}/{len(s)} = {k/len(s):.3f}  95% CI {wilson(k, len(s))}  bands {bands}', flush=True)
    labels = [label for label, _ in runs]
    for i, a in enumerate(labels):
        for b in labels[i + 1:]:
            only_a = sum(x and not y for x, y in zip(results[a], results[b]))
            only_b = sum(y and not x for x, y in zip(results[a], results[b]))
            summary['pairwise'][f'{a}__vs__{b}'] = {'only_first': only_a, 'only_second': only_b,
                                                     'exact_mcnemar_p': exact_mcnemar(only_a, only_b)}
    write_json(out / 'summary.json', summary)
    print('SUMMARY=' + str(out / 'summary.json'), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
