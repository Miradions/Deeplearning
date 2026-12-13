"""Pre-submission and archive-integrity checks for OOD generalization evaluations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE.parent))
from scripts import ood_generalization as ood  # noqa: E402


def _must_be_committed(path: Path, root: Path) -> None:
    rel = path.resolve().relative_to(root.resolve()).as_posix()
    probe = subprocess.run(['git', '-C', str(root), 'cat-file', '-e', f'HEAD:{rel}'],
                           capture_output=True, check=False)
    if probe.returncode:
        raise ValueError(f'Required OOD artifact is not committed: {rel}')
    dirty = subprocess.run(['git', '-C', str(root), 'diff', '--quiet', 'HEAD', '--', rel],
                           capture_output=True, check=False)
    if dirty.returncode:
        raise ValueError(f'Committed OOD artifact differs from working copy: {rel}')


def validate_inputs(root: Path, data_dir: Path,
                    provenance: Path = ood.PROVENANCE_DEFAULT,
                    development_analysis: Path | None = None,
                    config_path: Path = ood.BASE_CONFIG) -> dict:
    branch = subprocess.run(['git', '-C', str(root), 'branch', '--show-current'],
                            capture_output=True, text=True, check=True).stdout.strip()
    if branch != 'improving':
        raise ValueError('OOD evaluation requires branch improving')
    _must_be_committed(provenance, root)
    _must_be_committed(config_path, root)
    sets = ood.validate_dev_test(data_dir, config_path)
    for path in [data_dir / f'ood_{split}_master_v1.json' for split in ood.SPLITS]:
        _must_be_committed(path, root)
    for split in ood.SPLITS:
        for condition in ood.CONDITIONS:
            _must_be_committed(data_dir / f'ood_{split}_{condition}_v1.json', root)
    # Resolve exact VSC paths only from the committed, known hash snapshot.
    records = json.loads(provenance.read_text(encoding='utf-8'))
    bykey = {(r['role'], int(r['seed'])): r for r in [*records['records'], *records['candidate_records']]}
    runs = {}
    for ramp in (100, 400):
        role = 'matched_sustained_bc_comparator' if ramp == 100 else 'candidate_actor_lr_ramp400'
        for seed in range(3):
            key = f'ramp{ramp}_s{seed}'
            record = bykey.get((role, seed))
            if not record:
                raise ValueError(f'Missing archived VSC checkpoint provenance for {key}')
            run = Path(record['run_dir'])
            for name in ('final_model.zip', 'vecnormalize.pkl', 'config.yaml'):
                path = run / name
                if not path.is_file() or path.stat().st_size == 0:
                    raise ValueError(f'{key}: unavailable or empty {name}: {path}')
            config = ood.load_config(run / 'config.yaml')
            base = ood.load_config(config_path)
            if config['env'] != base['env']:
                raise ValueError(f'{key}: environment config differs from the training-support config')
            norm = config.get('normalize', {})
            if norm != {'norm_obs': True, 'norm_reward': False, 'clip_obs': 10.0}:
                raise ValueError(f'{key}: observation normalization config mismatch')
            runs[key] = run
    hashes = ood.verify_provenance(runs, provenance)
    development_gate = None
    if development_analysis is not None:
        analysis_path = development_analysis.resolve()
        archive_dir = analysis_path.parent
        for path in (analysis_path, archive_dir / 'summary.json', *archive_dir.glob('development_*.json')):
            _must_be_committed(path, root)
        development_gate = ood.validate_development_analysis(
            analysis_path, data_dir, provenance, config_path)
    return {'branch': branch, 'sets': sets, 'provenance': hashes,
            'development_gate': development_gate,
            'locked_test_once_rule': 'locked evaluator requires passing development expert-gate analysis'}


def validate_archive(archive: Path, split: str, data_dir: Path | None = None) -> dict:
    summary_path = archive / 'summary.json'
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    if summary.get('split') != split or summary.get('schema') != 'ood-evaluation-archive-v1':
        raise ValueError('Evaluation summary has the wrong split/schema')
    if split == 'locked':
        gate = summary.get('development_expert_feasibility') or {}
        if (gate.get('gate_passed') is not True
                or gate.get('expert_position_only_rate', 0) < .90
                or gate.get('expert_combined_rate', 0) < .90):
            raise ValueError('Locked archive lacks the passing development expert feasibility record')
    required = {f'{split}_{condition}_{policy}.json'
                for condition in ood.CONDITIONS for policy in ('expert', *ood.POLICY_LABELS)}
    actual = {p.name for p in archive.glob(f'{split}_*.json')}
    if actual != required:
        raise ValueError(f'Archive episode file matrix mismatch: missing={sorted(required-actual)}, extra={sorted(actual-required)}')
    hashes = {}
    expected_n = ood.SPLITS[split][1]
    set_payloads = ({condition: json.loads((data_dir / f'ood_{split}_{condition}_v1.json').read_text(encoding='utf-8'))
                     for condition in ood.CONDITIONS} if data_dir else None)
    if data_dir:
        expected_set_hashes = {condition: ood.sha256(data_dir / f'ood_{split}_{condition}_v1.json')
                               for condition in ood.CONDITIONS}
        actual_set_hashes = ood.validate_condition_hashes(
            summary.get('eval_set_hashes'), source=f'{split} archive summary')
        if actual_set_hashes != expected_set_hashes:
            raise ValueError(f'{split} archive evaluation-set hashes differ from supplied pose files')
    for path in sorted(archive.glob(f'{split}_*.json')):
        payload = json.loads(path.read_text(encoding='utf-8'))
        stem = path.stem
        rest = stem[len(split) + 1:] if stem.startswith(split + '_') else ''
        condition = next((name for name in ood.CONDITIONS if rest.startswith(name + '_')), '')
        policy = rest[len(condition) + 1:] if condition else ''
        if condition not in ood.CONDITIONS or policy not in ('expert', *ood.POLICY_LABELS):
            raise ValueError(f'{path.name}: unknown condition or policy label')
        if payload.get('condition') != condition or payload.get('policy') != policy:
            raise ValueError(f'{path.name}: embedded condition/policy mismatch')
        expected_set_hash = summary.get('eval_set_hashes', {}).get(condition)
        if payload.get('eval_set_sha256') != expected_set_hash:
            raise ValueError(f'{path.name}: evaluation-set hash differs from summary')
        rows = payload.get('episodes')
        if len(rows) != expected_n:
            raise ValueError(f'{path.name}: expected {expected_n} episodes, got {len(rows)}')
        ids = [row['context_id'] for row in rows]
        if ids != list(range(expected_n)):
            raise ValueError(f'{path.name}: episode IDs are missing, duplicated, or unordered')
        for row in rows:
            terminal = row.get('terminal_predicates', {})
            required_predicates = {'release', 'support', 'robot_clearance', 'alignment', 'stability', 'success_detector'}
            if not required_predicates.issubset(terminal):
                raise ValueError(f'{path.name}: missing terminal predicates')
            initial = row.get('initial_pose', {})
            if len(initial.get('values', [])) != 9:
                raise ValueError(f'{path.name}: full nine-value initial pose missing')
            if not {'movable_position_xyz', 'movable_yaw_rad', 'movable_quaternion_wxyz',
                    'target_position_xyz', 'target_yaw_rad', 'target_quaternion_wxyz'}.issubset(initial):
                raise ValueError(f'{path.name}: explicit movable/target pose fields missing')
        if set_payloads:
            expected_contexts = set_payloads[condition]['contexts']
            for row, context in zip(rows, expected_contexts):
                if row['context_id'] != context['context_id'] or row['initial_pose']['values'] != context['pose']:
                    raise ValueError(f'{path.name}: archived pose/context does not match committed condition set')
        hashes[path.name] = ood.sha256(path)
    if hashes != summary.get('episode_files'):
        raise ValueError('Summary episode-file hashes differ from archived files')
    expected_replays = {f'{condition}/{policy}' for condition in ood.CONDITIONS
                        for policy in ('expert', *ood.POLICY_LABELS)}
    if set(summary.get('runtime', {}).get('replay_check', {})) != expected_replays or not all(
            summary['runtime']['replay_check'].values()):
        raise ValueError('Deterministic replay checks are missing or failed')
    return {'split': split, 'episodes_per_policy_condition': expected_n,
            'files': len(hashes), 'episode_file_hashes': hashes, 'pass': True}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    a = sub.add_parser('inputs')
    a.add_argument('--repo-root', type=Path, default=ROOT)
    a.add_argument('--data-dir', type=Path, required=True)
    a.add_argument('--provenance', type=Path, default=ood.PROVENANCE_DEFAULT)
    a.add_argument('--development-analysis', type=Path,
                   help='revalidate the committed development archive and gate before locked submission')
    a.add_argument('--config', type=Path, default=ood.BASE_CONFIG)
    a.set_defaults(func=lambda x: validate_inputs(x.repo_root.resolve(), x.data_dir,
                                                   x.provenance, x.development_analysis, x.config))
    a = sub.add_parser('archive')
    a.add_argument('--archive', type=Path, required=True)
    a.add_argument('--data-dir', type=Path)
    a.add_argument('--split', choices=tuple(ood.SPLITS), required=True)
    a.set_defaults(func=lambda x: validate_archive(x.archive, x.split, x.data_dir))
    args = p.parse_args(argv)
    print(json.dumps(args.func(args), indent=2))
    print(f'OOD_{args.command.upper()}_VALIDATION=PASS')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
