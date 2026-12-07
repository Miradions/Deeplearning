"""Render the preregistered OOD analysis JSON as a compact reviewable Markdown report."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

POLICY_ORDER = ('expert', *(f'ramp{ramp}_s{seed}' for ramp in (100, 400) for seed in range(3)))
CONDITION_ORDER = ('reference', 'position_only', 'yaw_symmetry_only', 'combined')
PAIRED_CONTRASTS = ('position_only-minus-reference', 'yaw_symmetry_only-minus-reference',
                    'combined-minus-reference', 'combined-minus-position_only')


def _pct(value: float) -> str:
    return f'{100 * value:.1f}%'


def _interval(values) -> str:
    return f'[{_pct(values[0])}, {_pct(values[1])}]'


def render_summary(analysis: dict) -> str:
    if analysis.get('schema') != 'ood-analysis-v1' or analysis.get('split') != 'locked':
        raise ValueError('Expected a locked OOD analysis document')
    lines = [
        '# Locked OOD generalization results',
        '',
        f"Contexts per condition: {analysis['contexts']}. Confidence intervals are Wilson 95%.",
        'Per-seed policy rates are shown separately; the seed-family summary is equally weighted.',
        '',
        '## Stable stacking and task progression',
        '',
    ]
    for condition in CONDITION_ORDER:
        lines.extend([f'### {condition.replace("_", " ").title()}', '',
                      '| Policy | Stable success | Max stage 0 / 1 / 2 / 3 | Grasp reached | Lift reached | Place reached | Release | Support | Robot clear | Alignment | Stable at end | Failure mechanisms |',
                      '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|'])
        metrics = analysis['conditions'][condition]
        for policy in POLICY_ORDER:
            item = metrics[policy]
            counts = {int(k): int(v) for k, v in item['stage_counts'].items()}
            n = int(item['n'])
            stage_cells = ' / '.join(str(counts.get(stage, 0)) for stage in range(4))
            predicate = item['terminal_predicate_rates']
            reached = [sum(v for stage, v in counts.items() if stage >= threshold) / n
                       for threshold in (1, 2, 3)]
            failures = ', '.join(f'{name}={count}' for name, count in
                                 sorted(item['failure_mechanisms'].items()) if name != 'success') or '-'
            lines.append(
                f"| {policy} | {item['successes']}/{n} ({_pct(item['rate'])}), {_interval(item['wilson95'])} "
                f"| {stage_cells} | {_pct(reached[0])} | {_pct(reached[1])} | {_pct(reached[2])} "
                f"| {_pct(predicate['release'])} | {_pct(predicate['support'])} "
                f"| {_pct(predicate['robot_clearance'])} | {_pct(predicate['alignment'])} "
                f"| {_pct(predicate['stability'])} | {failures} |")
        family_rates = [sum(metrics[f'ramp{ramp}_s{seed}']['rate'] for seed in range(3)) / 3
                        for ramp in (100, 400)]
        lines.extend(['', f"Equal-weight seed means: ramp-100 {_pct(family_rates[0])}; "
                      f"ramp-400 {_pct(family_rates[1])}.", ''])

    lines.extend(['## Paired condition comparisons', '',
                  'Positive risk differences favor the first named condition. McNemar p-values are exact; '
                  'bootstrap intervals use the preregistered context-cluster procedure.', '',
                  '| Policy | Contrast | Difference | Bootstrap 95% | Discordant first / second | Exact p |',
                  '|---|---|---:|---:|---:|---:|'])
    for policy in POLICY_ORDER:
        for contrast in PAIRED_CONTRASTS:
            item = analysis['contrasts'][policy][contrast]
            left, right = contrast.split('-minus-')
            lines.append(f"| {policy} | {left} - {right} | {_pct(item['risk_difference'])} "
                         f"| {_interval(item['bootstrap95'])} "
                         f"| {item['discordant_left_only']} / {item['discordant_right_only']} "
                         f"| {item['exact_mcnemar_p']:.6g} |")
    lines.extend(['', '## Matched ramp comparisons', '',
                  '| Condition | Seed | 400-ramp minus 100-ramp | Discordant 400 / 100 | Exact p | Holm p* |',
                  '|---|---:|---:|---:|---:|---:|'])
    adjusted = analysis['criteria'].get('holm_adjusted_p', {}).get(
        'ramp400_vs_ramp100_position_and_combined', {})
    for condition in CONDITION_ORDER:
        for seed in range(3):
            key = f'ramp400_vs_ramp100_{condition}_s{seed}'
            item = analysis['contrasts'][key]
            holm_key = f'{condition}_s{seed}'
            holm_p = adjusted.get(holm_key, {}).get('holm_p')
            lines.append(f"| {condition} | {seed} | {_pct(item['risk_difference'])} "
                         f"| {item['400_only']} / {item['100_only']} | {item['exact_mcnemar_p']:.6g} "
                         f"| {holm_p:.6g} |" if holm_p is not None else
                         f"| {condition} | {seed} | {_pct(item['risk_difference'])} "
                         f"| {item['400_only']} / {item['100_only']} | {item['exact_mcnemar_p']:.6g} | n/a |")
    lines.extend(['', '*Holm correction applies to the preregistered six matched position-only and combined tests. '
                  'Other-condition p-values are descriptive.', '', '## Preregistered criteria', ''])
    criteria = analysis['criteria']
    feasibility = criteria['physical_task_feasibility']
    lines.extend([
        f"- Expert feasibility: position-only {_pct(feasibility['expert_position_only_rate'])}; "
        f"combined {_pct(feasibility['expert_combined_rate'])}; pass={feasibility['expert_gate_passes']}.",
    ])
    for ramp in (100, 400):
        capability = criteria[f'position_capability_ramp{ramp}']
        lines.append(f"- Ramp-{ramp} position capability: pass={capability['passes']}; "
                     f"equal-weight paired drops: " + ', '.join(
                         f"{condition} {_pct(drop)}" for condition, drop in
                         capability['equal_weight_mean_paired_drop'].items()) + '.')
        for key in (f'yaw_only_vs_reference_ramp{ramp}',
                    f'combined_vs_position_only_ramp{ramp}'):
            criterion = criteria[key]
            lines.append(f"- {key}: pass={criterion['passes']}; "
                         f"passing seeds={criterion['passing_seeds']}/3.")
    lines.append(f"- Capability objective met: {criteria['capability_objective_met']}.")
    lines.extend(['', '## Interpretation limits', '',
                  "- Stage attainment uses each episode's recorded maximum stage. Terminal predicates are "
                  'reported separately and do not imply a causal failure mechanism.',
                  '- Yaw-symmetry-only and combined conditions are quaternion representation stress for '
                  'C4-equivalent cube orientations, not unseen physical cube geometry.',
                  '- This report summarizes the locked evaluation only; it does not select or tune a checkpoint.', ''])
    return '\n'.join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    analysis = json.loads(args.analysis.read_text(encoding='utf-8'))
    args.output.write_text(render_summary(analysis), encoding='utf-8')
    print(f'OOD_MARKDOWN_SUMMARY={args.output}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
