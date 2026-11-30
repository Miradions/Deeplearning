"""Apply the preregistered paired decision rules to the fresh sustained-BC test."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

PROJECT_FILES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_FILES))
from agents.statistics import exact_mcnemar, wilson


def analyze(eval_dir: Path, eval_set: Path) -> dict:
    expected_hash = hashlib.sha256(eval_set.read_bytes()).hexdigest()
    summary = json.loads((eval_dir / 'summary.json').read_text(encoding='utf-8'))
    if summary.get('eval_set_sha256') != expected_hash or summary.get('checkpoint') != 'final':
        raise ValueError('Result summary does not match the locked set or final-checkpoint rule')
    runs = {}
    for seed in range(3):
        for arm in ('decay', 'sustained'):
            label = f'{arm}_s{seed}'
            path = eval_dir / f'{label}.json'
            payload = json.loads(path.read_text(encoding='utf-8'))
            if payload.get('eval_set') != str(eval_set.resolve()):
                raise ValueError(f'{label}: per-policy evaluation path mismatch')
            episodes = payload.get('episodes')
            if not isinstance(episodes, list) or len(episodes) != 200:
                raise ValueError(f'{label}: expected exactly 200 test episodes')
            if any(not isinstance(row.get('success'), bool) for row in episodes):
                raise ValueError(f'{label}: success outcomes must be booleans')
            runs[label] = [row['success'] for row in episodes]

    by_seed = {}
    pooled_first = pooled_second = 0
    all_differences = []
    for seed in range(3):
        baseline = runs[f'decay_s{seed}']
        treatment = runs[f'sustained_s{seed}']
        if len(baseline) != len(treatment):
            raise ValueError(f'seed {seed}: paired test lengths differ')
        only_sustained = sum(t and not b for b, t in zip(baseline, treatment))
        only_decay = sum(b and not t for b, t in zip(baseline, treatment))
        n = len(baseline)
        decay_successes, sustained_successes = sum(baseline), sum(treatment)
        difference = sustained_successes / n - decay_successes / n
        by_seed[str(seed)] = {
            'episodes': n,
            'decay_successes': decay_successes,
            'decay_rate': decay_successes / n,
            'decay_wilson95': wilson(decay_successes, n),
            'sustained_successes': sustained_successes,
            'sustained_rate': sustained_successes / n,
            'sustained_wilson95': wilson(sustained_successes, n),
            'gain': difference,
            'only_sustained': only_sustained,
            'only_decay': only_decay,
            'exact_mcnemar_p': exact_mcnemar(only_sustained, only_decay),
        }
        all_differences.append(difference)
        pooled_first += only_sustained
        pooled_second += only_decay

    viability = sum(row['sustained_rate'] >= 0.80 for row in by_seed.values())
    supporting = [seed for seed, row in by_seed.items()
                  if row['gain'] >= 0.20 and row['exact_mcnemar_p'] < 0.05]
    nonnegative = all(value >= 0 for value in all_differences)
    return {
        'eval_set_sha256': expected_hash,
        'checkpoint': 'final',
        'by_seed': by_seed,
        'pooled_discordance': {
            'only_sustained': pooled_first,
            'only_decay': pooled_second,
            'exact_mcnemar_p_descriptive': exact_mcnemar(pooled_first, pooled_second),
            'interpretation': 'descriptive across seeds; pose contexts are repeated by seed',
        },
        'predeclared_decision': {
            'task_viability_seed_count_ge_80_percent': viability,
            'treatment_supporting_seed_ids': supporting,
            'all_seed_gains_nonnegative': nonnegative,
            'treatment_supported': viability >= 2 and len(supporting) >= 2 and nonnegative,
        },
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--eval-dir', type=Path, required=True)
    parser.add_argument('--eval-set', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    result = analyze(args.eval_dir, args.eval_set)
    output = args.output or args.eval_dir / 'sustained-bc-analysis.json'
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps(result['predeclared_decision'], sort_keys=True))
    print(f'SUSTAINED_BC_ANALYSIS=PASS output={output}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
