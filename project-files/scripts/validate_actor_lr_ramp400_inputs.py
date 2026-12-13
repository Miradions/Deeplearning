"""Validate complete BC, matched-control, and candidate provenance before evaluation."""
from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path
import re
import sys

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
import validate_sustained_bc_inputs as sustained  # noqa: E402
from validate_actor_lr_ramp400_eval_sets import validate as validate_sets  # noqa: E402

BC_LOG = 'stack-bc-62909315_{seed}.out'
CONTROL_LOG = 'ppo-sustained-bc-63006616_{seed}.out'
DEV = 'project-files/evaluation/stack_dev_both_yaw_actor_ramp400_v1.json'
TEST = 'project-files/evaluation/stack_test_both_yaw_actor_ramp400_v1.json'
ARTIFACTS = ('final_model.zip', 'vecnormalize.pkl', 'config.yaml', 'metadata.json',
             'summary.json', 'eval_set.json', 'eval_log.csv', 'progress.csv')
EXPECTED_CURVE_STEPS = [*range(50_000, 5_100_001, 50_000), 5_120_000]


def _tracked(root: Path, relative: str):
    import subprocess
    result = subprocess.run(['git', '-C', str(root), 'cat-file', '-e', f'HEAD:{relative}'],
                            capture_output=True, check=False)
    if result.returncode:
        raise ValueError(f'Evaluation set must be committed before scheduling: {relative}')
    result = subprocess.run(['git', '-C', str(root), 'diff', '--quiet', 'HEAD', '--', relative], check=False)
    if result.returncode:
        raise ValueError(f'Evaluation set differs from its committed copy: {relative}')


def _read_run(log: Path) -> tuple[Path, str]:
    if not log.is_file():
        raise ValueError(f'Missing run log: {log.name}')
    text = log.read_text(encoding='utf-8')
    matches = re.findall(r'^RUN_DIR=(\S+)\s*$', text, re.MULTILINE)
    if len(matches) != 1:
        raise ValueError(f'{log.name}: expected exactly one RUN_DIR record, found {len(matches)}')
    path = Path(matches[0]).expanduser()
    if not path.is_dir():
        raise ValueError(f'{log.name}: run directory is unavailable: {path}')
    return path.resolve(), text


def _source_hashes(run: Path, source: Path, label: str):
    metadata = sustained._read_json(run / 'metadata.json', f'{label} metadata')
    hashes = metadata.get('source_sha256')
    for filename in ('final_model.zip', 'vecnormalize.pkl', 'config.yaml'):
        if not isinstance(hashes, dict) or hashes.get(filename) != sustained._sha256(source / filename):
            raise ValueError(f'{label}: recorded source hash mismatch for {filename}')
    if Path(metadata.get('source_run', '')).resolve() != source.resolve():
        raise ValueError(f'{label}: source_run differs from seed-matched BC source')
    return metadata


def _validate_monitoring(run: Path, bc: Path, label: str):
    if (run / 'eval_set.json').read_bytes() != (bc / 'eval_set.json').read_bytes():
        raise ValueError(f'{label}: monitoring set differs from BC source')
    if sustained._read_json(run / 'metadata.json', label).get('eval_sha256') != sustained._sha256(bc / 'eval_set.json'):
        raise ValueError(f'{label}: monitoring set digest mismatch')
    with (run / 'eval_log.csv').open(encoding='utf-8', newline='') as handle:
        rows = list(csv.DictReader(handle))
    try:
        steps = [int(float(row['timesteps'])) for row in rows]
    except (KeyError, ValueError) as exc:
        raise ValueError(f'{label}: invalid eval_log.csv timesteps') from exc
    if steps != EXPECTED_CURVE_STEPS:
        raise ValueError(f'{label}: evaluation callback schedule mismatch; expected absolute 50k schedule and final 5.12M row')


def _validate_ppo(run: Path, seed: int, bc: Path, *, ramp: int, label: str):
    for name in ARTIFACTS:
        if not (run / name).is_file() or (run / name).stat().st_size == 0:
            raise ValueError(f'{label}: missing/empty {name}')
    metadata = _source_hashes(run, bc, label)
    summary = sustained._read_json(run / 'summary.json', f'{label} summary')
    if metadata.get('method') != 'ppo_from_bc' or metadata.get('seed') != seed:
        raise ValueError(f'{label}: method/seed mismatch')
    cfg = sustained._read_yaml(run / 'config.yaml', f'{label} config')
    if metadata.get('config') != cfg:
        raise ValueError(f'{label}: metadata config does not match saved config.yaml')
    if cfg.get('train', {}).get('total_timesteps') != 5_120_000:
        raise ValueError(f'{label}: config budget differs from 5.12M')
    bc_config = sustained._read_yaml(bc / 'config.yaml', f'{label} BC source config')
    expected_config = copy.deepcopy(bc_config)
    expected_config['name'] = 'ppo_from_bc_' + str(expected_config.get('name', 'stack'))
    expected_config.setdefault('train', {})['total_timesteps'] = 5_120_000
    expected_config['train']['seeds'] = [seed]
    expected_config.setdefault('eval', {})['path'] = str(bc / 'eval_set.json')
    if cfg != expected_config:
        raise ValueError(f'{label}: PPO config changes source environment/reward/hyperparameters beyond the fixed trainer overrides')
    if cfg.get('eval', {}).get('episodes') != 50 or cfg.get('eval', {}).get('freq') != 50_000:
        raise ValueError(f'{label}: evaluation must use the shared 50-pose set every 50,000 absolute steps')
    if (summary.get('method') != 'ppo_from_bc' or summary.get('status') != 'complete'
            or summary.get('timesteps') != 5_120_000
            or summary.get('requested_timesteps') != 5_120_000):
        raise ValueError(f'{label}: run did not complete the exact 5.12M-step budget')
    expected = {'init_std': 0.3, 'critic_warmup_rollouts': 100,
                'actor_lr_ramp_rollouts': ramp, 'bc_coef': 1.0,
                'bc_decay': 1.0, 'bc_batch_size': 256}
    finetune = metadata.get('finetune', {})
    if any(finetune.get(key) != value for key, value in expected.items()):
        raise ValueError(f'{label}: finetune metadata differs from preregistered {ramp}-ramp settings')
    if finetune.get('normalizer') != 'student normalizer reused and frozen (no running updates during PPO)':
        raise ValueError(f'{label}: frozen BC normalizer provenance is not recorded')
    bc_metadata = sustained._read_json(bc / 'metadata.json', f'{label} BC metadata')
    if metadata.get('dataset') != bc_metadata.get('dataset') or metadata.get('dataset_collection_transitions') != bc_metadata.get('dataset_collection_transitions'):
        raise ValueError(f'{label}: demonstration dataset lineage differs from its BC source')
    if metadata.get('initial_reproduces_student') is not True:
        raise ValueError(f'{label}: pre-training BC actor reproduction did not pass')
    _validate_monitoring(run, bc, label)


def _check_base(root: Path):
    branch = sustained.subprocess.run(['git', '-C', str(root), 'branch', '--show-current'],
                                     capture_output=True, text=True, check=False)
    if branch.returncode or branch.stdout.strip() != 'improving':
        raise ValueError('Actor LR ramp jobs require the improving branch')
    _tracked(root, DEV)
    _tracked(root, TEST)
    validate_sets(root / DEV, root / TEST)
    sources = {}
    for seed in range(3):
        bc, _, _ = sustained._validate_bc_seed(root, seed)
        control, control_log_text = _read_run(root / CONTROL_LOG.format(seed=seed))
        logged_source = re.findall(rf'^SUSTAINED_BC seed={seed} source_bc=(\S+)\s+matched_decay_baseline=',
                                   control_log_text, re.MULTILINE)
        if len(logged_source) != 1 or Path(logged_source[0]).resolve() != bc.resolve():
            raise ValueError(f'seed {seed}: 63006616 log does not identify the tracked BC source')
        _validate_ppo(control, seed, bc, ramp=100, label=f'63006616 control seed {seed}')
        sources[seed] = (bc, control)
    return sources


def validate_training_inputs(root: Path) -> dict:
    sources = _check_base(root)
    return {str(seed): {'bc_run': str(sources[seed][0]),
                        'matched_sustained_63006616': str(sources[seed][1])}
            for seed in range(3)}


def validate_evaluation_inputs(root: Path, train_job: str) -> dict:
    if not re.fullmatch(r'\d+', train_job):
        raise ValueError('--train-job must be a numeric SLURM array master job ID')
    sources = _check_base(root)
    report = {}
    for seed in range(3):
        candidate, _ = _read_run(root / f'ppo-actor-lr-ramp400-{train_job}_{seed}.out')
        bc, control = sources[seed]
        _validate_ppo(candidate, seed, bc, ramp=400, label=f'candidate seed {seed}')
        report[str(seed)] = {'bc_run': str(bc), 'matched_sustained_63006616': str(control),
                             'candidate': str(candidate)}
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo-root', type=Path, default=ROOT)
    parser.add_argument('--phase', choices=('training', 'evaluation'), default='training')
    parser.add_argument('--train-job')
    args = parser.parse_args(argv)
    root = args.repo_root.resolve()
    if args.phase == 'evaluation':
        if not args.train_job:
            parser.error('--train-job is required for evaluation phase')
        checked = validate_evaluation_inputs(root, args.train_job)
    else:
        if args.train_job:
            parser.error('--train-job is only valid for evaluation phase')
        checked = validate_training_inputs(root)
    print(json.dumps({'ACTOR_LR_RAMP400_INPUTS': 'PASS', 'phase': args.phase,
                      'seeds': checked}, indent=2))


if __name__ == '__main__':
    main()
