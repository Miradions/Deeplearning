"""Clean 40-versus-80-epoch recurrent BC comparison on the original expert corpus."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agents.common import collect_versions
from agents.statistics import exact_mcnemar
from agents.three_cube_recurrent import RecurrentController, RecurrentStackActor
from scripts.train_three_cube_recurrent import contexts, fit, score
from scripts.evaluate_three_cubes import CONFIG, sha256, write_json

ROOT = Path(__file__).resolve().parents[2]
SETS = ROOT / 'project-files/evaluation/three-cube-bc-epochs-v1'
SOURCE = ROOT / 'runs/three-cube-recurrent-pilot-seed0'


def prepare():
    SETS.mkdir(parents=True, exist_ok=False)
    for label, seed, n in [('development', 20261225, 40), ('locked', 20261226, 100)]:
        write_json(SETS / f'{label}.json', {'seed': seed, 'contexts': contexts(seed, n),
                                          'config_sha256': sha256(CONFIG)})


def load_expert_corpus(source):
    metadata = json.loads((source / 'metadata.json').read_text())
    corpus = source / 'expert-demonstrations'
    record = json.loads((corpus / 'metadata.json').read_text())
    path = corpus / 'demonstrations.npz'
    if sha256(path) != record['dataset_sha256']:
        raise ValueError('Original expert corpus hash mismatch')
    val_ids = set(metadata['validation_context_ids'])
    training, validation = [], []
    with np.load(path, allow_pickle=False) as arrays:
        for episode in record['episodes']:
            if not episode['both_placements_succeeded']:
                continue
            destination = validation if episode['context_id'] in val_ids else training
            for placement in range(2):
                prefix = f'episode{episode["context_id"]}_placement{placement}_'
                destination.append({name: arrays[prefix + name].copy()
                                    for name in ('observations', 'actions', 'phases')})
    return training, validation, record, metadata


def run(output, results):
    began = time.perf_counter()
    train, validation, corpus, source_metadata = load_expert_corpus(SOURCE)
    all_obs = np.concatenate([s['observations'] for s in train])
    mean, var = all_obs.mean(axis=0, dtype=np.float64), all_obs.var(axis=0, dtype=np.float64)
    if not np.isclose(mean[31], source_metadata['target_z_mean']):
        raise ValueError('Reconstructed normalization differs from original training split')
    torch.manual_seed(0)
    controller = RecurrentController(RecurrentStackActor(), mean, var)
    output.mkdir(parents=True, exist_ok=False)
    results.mkdir(parents=True, exist_ok=False)
    dev_path, test_path = SETS / 'development.json', SETS / 'locked.json'
    dev = json.loads(dev_path.read_text())['contexts']
    # Check all new evaluation contexts against every original demonstration start.
    train_keys = {tuple(r['first_pose'] + r['third_pose']) for r in corpus['contexts']}
    eval_keys = set()
    for path in (dev_path, test_path):
        keys = {tuple(r['first_pose'] + r['third_pose'])
                for r in json.loads(path.read_text())['contexts']}
        if keys & (train_keys | eval_keys):
            raise ValueError('Training/development/test pose overlap')
        eval_keys |= keys
    metadata = {'method': 'recurrent_behavior_cloning', 'model_seed': 0,
                'comparison': '40 vs 80 epochs; same data/split/normalizer/architecture/optimizer trajectory',
                'source_corpus_sha256': corpus['dataset_sha256'],
                'source_run': str(SOURCE.resolve()), 'training_sequences': len(train),
                'validation_sequences': len(validation),
                'development_sha256': sha256(dev_path), 'locked_sha256': sha256(test_path),
                'runtime': collect_versions(), 'target_z_mean': float(mean[31]),
                'target_z_std': float(np.sqrt(var[31] + 1e-8))}
    write_json(results / 'metadata.json', metadata)
    write_json(output / 'metadata.json', metadata)
    fit(controller, train, validation, 80, results / 'training.csv', 0,
        output / 'latest_model.pt', dev, results, began + 60 * 60, snapshot_epochs=(40, 80))
    checkpoints = {epoch: output / f'round0-epoch{epoch}.pt' for epoch in (40, 80)}
    if not all(p.is_file() for p in checkpoints.values()):
        raise RuntimeError('Comparison incomplete; do not evaluate locked poses')
    write_json(results / 'final-checkpoints.json', {
        str(epoch): {'path': str(path.resolve()), 'sha256': sha256(path)}
        for epoch, path in checkpoints.items()})
    test = json.loads(test_path.read_text())['contexts']
    metrics = {str(epoch): score(RecurrentController.load(path), test,
                                results / f'locked-epoch{epoch}.json')
               for epoch, path in checkpoints.items()}
    a = json.loads((results / 'locked-epoch80.json').read_text())['episodes']
    b = json.loads((results / 'locked-epoch40.json').read_text())['episodes']
    only80 = sum(x['success'] and not y['success'] for x, y in zip(a, b))
    only40 = sum(y['success'] and not x['success'] for x, y in zip(a, b))
    summary = {'status': 'complete', 'model_seed': 0, 'locked_test': metrics,
               'paired_80_only': only80, 'paired_40_only': only40,
               'exact_mcnemar_p': exact_mcnemar(only80, only40),
               'epoch80_ge_80pct': metrics['80']['success_rate'] >= .80,
               'wall_seconds': time.perf_counter() - began,
               'interpretation': 'One-seed clean recurrent BC duration comparison; not PPO and not a three-seed claim.'}
    write_json(results / 'summary.json', summary)
    print('FINAL', json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--results-dir', type=Path)
    args = parser.parse_args()
    if args.prepare:
        prepare()
    else:
        if args.output_dir is None or args.results_dir is None:
            parser.error('--output-dir and --results-dir are required')
        run(args.output_dir, args.results_dir)


if __name__ == '__main__':
    main()
