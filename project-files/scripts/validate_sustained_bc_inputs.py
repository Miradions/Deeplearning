"""Validate tracked sources and artifacts before sustained-BC jobs are scheduled."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import zipfile

import yaml

SCRIPTS = Path(__file__).resolve().parent
PROJECT_FILES = SCRIPTS.parent
REPO_ROOT = PROJECT_FILES.parent
sys.path.insert(0, str(SCRIPTS))
from validate_sustained_bc_eval_sets import validate as validate_eval_sets

BC_LOG = 'stack-bc-62909315_{seed}.out'
DECAY_LOG = 'ppo-both-yaw-62909317_{seed}.out'
DEV_SET = 'project-files/evaluation/stack_dev_both_sustained_bc_v1.json'
TEST_SET = 'project-files/evaluation/stack_test_both_sustained_bc_v1.json'
BC_ARTIFACTS = ('final_model.zip', 'vecnormalize.pkl', 'config.yaml', 'metadata.json',
                'eval_set.json', 'evaluation.json')
# The evaluator consumes config/model/normalizer. Metadata and summary are additionally
# checked for lineage and successful completion; evaluation.json is a BC-only artifact.
PPO_ARTIFACTS = ('final_model.zip', 'vecnormalize.pkl', 'config.yaml', 'metadata.json', 'summary.json')
TRAINED_ARTIFACTS = ('final_model.zip', 'vecnormalize.pkl', 'config.yaml', 'metadata.json',
                     'summary.json', 'eval_set.json')


def _require_files(directory: Path, names: tuple[str, ...], label: str) -> None:
    missing = [name for name in names if not (directory / name).is_file() or (directory / name).stat().st_size == 0]
    if missing:
        raise ValueError(f'{label} {directory} is missing/empty artifacts: {", ".join(missing)}')


def _read_json(path: Path, label: str) -> dict:
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f'{label}: cannot read JSON {path}: {exc}') from exc
    if not isinstance(value, dict):
        raise ValueError(f'{label}: expected a JSON object in {path}')
    return value


def _read_yaml(path: Path, label: str) -> dict:
    try:
        value = yaml.safe_load(path.read_text(encoding='utf-8'))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f'{label}: cannot read YAML {path}: {exc}') from exc
    if not isinstance(value, dict):
        raise ValueError(f'{label}: expected a YAML mapping in {path}')
    return value


def _single_run_dir(log_path: Path) -> Path:
    if not log_path.is_file():
        raise ValueError(f'Missing tracked run log: {log_path.name}')
    matches = re.findall(r'^RUN_DIR=(\S+)\s*$', log_path.read_text(encoding='utf-8'), re.MULTILINE)
    if len(matches) != 1:
        raise ValueError(f'{log_path.name}: expected exactly one RUN_DIR record, found {len(matches)}')
    run_dir = Path(matches[0]).expanduser()
    if not run_dir.is_dir():
        raise ValueError(f'{log_path.name}: logged run directory is unavailable: {run_dir}')
    return run_dir.resolve()


def _repo_path(value: str | Path, repo_root: Path) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else repo_root / path).resolve()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _tracked(repo_root: Path, relative_path: str) -> None:
    committed = subprocess.run(['git', '-C', str(repo_root), 'cat-file', '-e', f'HEAD:{relative_path}'],
                               capture_output=True, text=True, check=False)
    if committed.returncode:
        raise ValueError(f'Evaluation set must exist and be committed before scheduling: {relative_path}')
    unchanged = subprocess.run(['git', '-C', str(repo_root), 'diff', '--quiet', 'HEAD', '--', relative_path],
                               check=False)
    if unchanged.returncode:
        raise ValueError(f'Evaluation set differs from its committed copy: {relative_path}')


def _validate_sets(repo_root: Path) -> None:
    branch = subprocess.run(['git', '-C', str(repo_root), 'branch', '--show-current'],
                            capture_output=True, text=True, check=False)
    if branch.returncode or branch.stdout.strip() != 'improving':
        raise ValueError('Sustained-BC jobs must be prepared from the improving branch')
    development = repo_root / DEV_SET
    test = repo_root / TEST_SET
    for path in (DEV_SET, TEST_SET):
        _tracked(repo_root, path)
    validate_eval_sets(development, test)


def _validate_bc_seed(repo_root: Path, seed: int) -> tuple[Path, Path, dict]:
    run_dir = _single_run_dir(repo_root / BC_LOG.format(seed=seed))
    _require_files(run_dir, BC_ARTIFACTS, f'BC seed {seed}')
    metadata = _read_json(run_dir / 'metadata.json', f'BC seed {seed} metadata')
    if metadata.get('method') != 'behavior_cloning' or metadata.get('seed') != seed:
        raise ValueError(f'BC seed {seed}: metadata method/seed mismatch')
    if metadata.get('eval_sha256') != _sha256(run_dir / 'eval_set.json'):
        raise ValueError(f'BC seed {seed}: saved evaluation set hash mismatch')
    bc_config = _read_yaml(run_dir / 'config.yaml', f'BC seed {seed} config')
    bc_eval_set = _read_json(run_dir / 'eval_set.json', f'BC seed {seed} evaluation set')
    bc_evaluation = _read_json(run_dir / 'evaluation.json', f'BC seed {seed} saved evaluation')
    try:
        expected_episodes = int(bc_config['eval']['episodes'])
        expected_poses = len(bc_eval_set['poses'])
        saved_episodes = bc_evaluation['episodes']
    except (TypeError, KeyError) as exc:
        raise ValueError(f'BC seed {seed}: config/evaluation does not contain expected episode fields') from exc
    if not isinstance(saved_episodes, list) or not 1 <= expected_episodes <= expected_poses \
            or len(saved_episodes) != expected_episodes:
        raise ValueError(f'BC seed {seed}: evaluation.json does not match configured episode count')
    if any(not isinstance(episode.get('success'), bool) for episode in saved_episodes):
        raise ValueError(f'BC seed {seed}: evaluation.json has a non-boolean success outcome')

    dataset = _repo_path(metadata.get('dataset', ''), repo_root)
    dataset_files = ('demonstrations.npz', 'metadata.json', 'config.yaml')
    _require_files(dataset, dataset_files, f'BC seed {seed} demonstration dataset')
    with zipfile.ZipFile(dataset / 'demonstrations.npz') as archive:
        if archive.testzip() is not None or not {
            'observations.npy', 'actions.npy', 'episode_ids.npy', 'phases.npy'
        }.issubset(archive.namelist()):
            raise ValueError(f'BC seed {seed}: demonstration NPZ is corrupt or missing required arrays')
    dataset_hashes = metadata.get('dataset_sha256')
    if not isinstance(dataset_hashes, dict):
        raise ValueError(f'BC seed {seed}: dataset_sha256 metadata is missing')
    for filename in dataset_files:
        expected = dataset_hashes.get(filename)
        if not isinstance(expected, str) or expected != _sha256(dataset / filename):
            raise ValueError(f'BC seed {seed}: demonstration dataset hash mismatch for {filename}')

    dataset_metadata = _read_json(dataset / 'metadata.json', f'BC seed {seed} dataset metadata')
    dataset_config = _read_yaml(dataset / 'config.yaml', f'BC seed {seed} dataset config')
    try:
        validation_set = _repo_path(dataset_config['eval']['path'], repo_root)
    except (TypeError, KeyError) as exc:
        raise ValueError(f'BC seed {seed}: dataset config has no evaluation-set path') from exc
    if not validation_set.is_file() or validation_set.stat().st_size == 0:
        raise ValueError(f'BC seed {seed}: dataset policy-validation set is unavailable: {validation_set}')
    validation_hash = dataset_metadata.get('validation_sha256')
    if not isinstance(validation_hash, str) or validation_hash != _sha256(validation_set):
        raise ValueError(f'BC seed {seed}: dataset policy-validation hash mismatch')
    if dataset_metadata.get('dataset_sha256') != _sha256(dataset / 'demonstrations.npz'):
        raise ValueError(f'BC seed {seed}: dataset metadata digest mismatch')
    if dataset_metadata.get('saved_config_sha256') != _sha256(dataset / 'config.yaml'):
        raise ValueError(f'BC seed {seed}: saved demonstration config digest mismatch')
    return run_dir, dataset, metadata


def _validate_decay_seed(repo_root: Path, seed: int, bc_run: Path) -> tuple[Path, dict]:
    log_path = repo_root / DECAY_LOG.format(seed=seed)
    run_dir = _single_run_dir(log_path)
    text = log_path.read_text(encoding='utf-8')
    lineage = re.findall(rf'^PPO_FROM_BC arm=yaw seed={seed} source=(\S+)\s*$', text, re.MULTILINE)
    if len(lineage) != 1 or Path(lineage[0]).resolve() != bc_run:
        raise ValueError(f'{log_path.name}: logged yaw-PPO source does not match the tracked BC RUN_DIR')
    _require_files(run_dir, PPO_ARTIFACTS, f'decay PPO seed {seed}')
    metadata = _read_json(run_dir / 'metadata.json', f'decay PPO seed {seed} metadata')
    summary = _read_json(run_dir / 'summary.json', f'decay PPO seed {seed} summary')
    if metadata.get('method') != 'ppo_from_bc' or metadata.get('seed') != seed:
        raise ValueError(f'decay PPO seed {seed}: metadata method/seed mismatch')
    _read_yaml(run_dir / 'config.yaml', f'decay PPO seed {seed} config')
    if Path(metadata.get('source_run', '')).resolve() != bc_run:
        raise ValueError(f'decay PPO seed {seed}: metadata source_run differs from tracked logs')
    source_hashes = metadata.get('source_sha256', {})
    for filename in ('final_model.zip', 'vecnormalize.pkl', 'config.yaml'):
        if source_hashes.get(filename) != _sha256(bc_run / filename):
            raise ValueError(f'decay PPO seed {seed}: source checkpoint hash mismatch for {filename}')
    expected_finetune = {'init_std': 0.3, 'critic_warmup_rollouts': 100,
                         'actor_lr_ramp_rollouts': 100, 'bc_coef': 1.0,
                         'bc_decay': 0.99, 'bc_batch_size': 256}
    finetune = metadata.get('finetune', {})
    if any(finetune.get(key) != value for key, value in expected_finetune.items()):
        raise ValueError(f'decay PPO seed {seed}: baseline finetuning settings differ from preregistration')
    if summary.get('status') != 'complete' or summary.get('timesteps') != 5_120_000:
        raise ValueError(f'decay PPO seed {seed}: preserved comparator is not a complete 5.12M-step run')
    return run_dir, metadata


def validate_training_inputs(repo_root: Path) -> dict:
    _validate_sets(repo_root)
    checked = {}
    bc_runs = {}
    for seed in range(3):
        bc_run, dataset, _ = _validate_bc_seed(repo_root, seed)
        decay_run, _ = _validate_decay_seed(repo_root, seed, bc_run)
        bc_runs[seed] = bc_run
        checked[str(seed)] = {'bc_run': str(bc_run), 'demonstrations': str(dataset),
                              'decay_baseline': str(decay_run)}
    return checked


def validate_evaluation_inputs(repo_root: Path, train_job: str) -> dict:
    if not re.fullmatch(r'\d+', train_job):
        raise ValueError('--train-job must be a numeric SLURM array job ID without a cluster suffix')
    checked = validate_training_inputs(repo_root)
    for seed in range(3):
        log_path = repo_root / f'ppo-sustained-bc-{train_job}_{seed}.out'
        run_dir = _single_run_dir(log_path)
        _require_files(run_dir, TRAINED_ARTIFACTS, f'sustained PPO seed {seed}')
        metadata = _read_json(run_dir / 'metadata.json', f'sustained PPO seed {seed} metadata')
        summary = _read_json(run_dir / 'summary.json', f'sustained PPO seed {seed} summary')
        if metadata.get('method') != 'ppo_from_bc' or metadata.get('seed') != seed:
            raise ValueError(f'sustained PPO seed {seed}: metadata method/seed mismatch')
        _read_yaml(run_dir / 'config.yaml', f'sustained PPO seed {seed} config')
        if Path(metadata.get('source_run', '')).resolve() != Path(checked[str(seed)]['bc_run']).resolve():
            raise ValueError(f'sustained PPO seed {seed}: source BC lineage mismatch')
        bc_run = Path(checked[str(seed)]['bc_run']).resolve()
        if (run_dir / 'eval_set.json').read_bytes() != (bc_run / 'eval_set.json').read_bytes() \
                or metadata.get('eval_sha256') != _sha256(bc_run / 'eval_set.json'):
            raise ValueError(f'sustained PPO seed {seed}: evaluation monitoring set differs from its BC source')
        source_hashes = metadata.get('source_sha256', {})
        for filename in ('final_model.zip', 'vecnormalize.pkl', 'config.yaml'):
            if source_hashes.get(filename) != _sha256(bc_run / filename):
                raise ValueError(f'sustained PPO seed {seed}: source checkpoint hash mismatch for {filename}')
        finetune = metadata.get('finetune', {})
        expected = {'init_std': 0.3, 'critic_warmup_rollouts': 100,
                    'actor_lr_ramp_rollouts': 100, 'bc_coef': 1.0,
                    'bc_decay': 1.0, 'bc_batch_size': 256}
        if any(finetune.get(key) != value for key, value in expected.items()):
            raise ValueError(f'sustained PPO seed {seed}: treatment settings differ from preregistration')
        if summary.get('status') != 'complete' or summary.get('timesteps') != 5_120_000:
            raise ValueError(f'sustained PPO seed {seed}: training did not complete the 5.12M-step budget')
        checked[str(seed)]['sustained_run'] = str(run_dir)
    return checked


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo-root', type=Path, default=REPO_ROOT)
    parser.add_argument('--phase', choices=('training', 'evaluation'), default='training')
    parser.add_argument('--train-job', help='completed sustained-BC array master job ID for evaluation phase')
    args = parser.parse_args(argv)
    root = args.repo_root.resolve()
    if args.phase == 'evaluation':
        if not args.train_job:
            parser.error('--train-job is required for evaluation phase')
        report = validate_evaluation_inputs(root, args.train_job)
    else:
        if args.train_job:
            parser.error('--train-job is only valid for evaluation phase')
        report = validate_training_inputs(root)
    print(json.dumps({'SUSTAINED_BC_INPUTS': 'PASS', 'phase': args.phase, 'seeds': report}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
