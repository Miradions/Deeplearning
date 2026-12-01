"""Read and hash VSC model/normalizer artifacts without opening or rewriting them."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = ROOT / 'experiments/manifests/actor-lr-ramp400-checkpoint-provenance.json'
LOGS = {
    'bc_source': 'stack-bc-62909315_{seed}.out',
    'matched_sustained_bc_comparator': 'ppo-sustained-bc-63006616_{seed}.out',
    'matched_decay_control': 'ppo-both-yaw-62909317_{seed}.out',
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def run_dir_from_log(path: Path) -> Path:
    if not path.is_file():
        raise ValueError(f'Missing run log: {path}')
    matches = re.findall(r'^RUN_DIR=(\S+)\s*$', path.read_text(encoding='utf-8'), re.MULTILINE)
    if len(matches) != 1:
        raise ValueError(f'{path.name}: expected exactly one RUN_DIR record, found {len(matches)}')
    run = Path(matches[0]).resolve()
    if not run.is_dir():
        raise ValueError(f'Logged run directory is unavailable: {run}')
    return run


def collect(manifest_path: Path, output: Path, train_job: str | None = None,
            repo_root: Path = ROOT) -> dict:
    repo_root = repo_root.resolve()
    manifest_path, output = manifest_path.resolve(), output.resolve()
    if output.exists():
        raise ValueError(f'Refusing to overwrite provenance output: {output}')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    expected = {(run['role'], int(run['seed'])): run for run in manifest['runs']}
    records = []
    now = dt.datetime.now(dt.timezone.utc).isoformat()
    for (role, seed), reference in sorted(expected.items()):
        run = run_dir_from_log(repo_root / LOGS[role].format(seed=seed))
        if run != Path(reference['run_dir']).resolve():
            raise ValueError(f'{role} seed {seed}: logged RUN_DIR differs from committed manifest')
        artifacts = {}
        for filename in ('final_model.zip', 'vecnormalize.pkl'):
            path = run / filename
            if not path.is_file() or path.stat().st_size == 0:
                raise ValueError(f'Missing/empty provenance artifact: {path}')
            artifacts[filename] = {'sha256': sha256(path), 'bytes': path.stat().st_size}
        records.append({'role': role, 'seed': seed, 'run_dir': str(run),
                        'artifacts': artifacts, 'recorded_utc': now})
    candidates = []
    if train_job is not None:
        if not re.fullmatch(r'\d+', train_job):
            raise ValueError('--train-job must be a numeric SLURM array master job ID')
        for seed in range(3):
            run = run_dir_from_log(repo_root / f'ppo-actor-lr-ramp400-{train_job}_{seed}.out')
            artifacts = {}
            for filename in ('final_model.zip', 'vecnormalize.pkl'):
                path = run / filename
                if not path.is_file() or path.stat().st_size == 0:
                    raise ValueError(f'Missing/empty candidate artifact: {path}')
                artifacts[filename] = {'sha256': sha256(path), 'bytes': path.stat().st_size}
            candidates.append({'role': 'candidate_actor_lr_ramp400', 'seed': seed,
                               'job_id': train_job, 'run_dir': str(run),
                               'artifacts': artifacts, 'recorded_utc': now})
    result = {
        'manifest': manifest.get('manifest'),
        'manifest_sha256': sha256(manifest_path),
        'collection_utc': now,
        'hash_method': 'SHA-256, streaming read-only; checkpoint/normalizer files are not modified',
        'records': records,
        'candidate_records': candidates,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--train-job')
    args = parser.parse_args(argv)
    result = collect(args.manifest, args.output, args.train_job)
    print(f"ACTOR_LR_RAMP400_PROVENANCE=PASS existing={len(result['records'])} "
          f"candidates={len(result['candidate_records'])} output={args.output}")


if __name__ == '__main__':
    main()
