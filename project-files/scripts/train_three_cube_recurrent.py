"""Bounded local recurrent BC/DAgger pilot, separate from historical PPO experiments."""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import datetime as dt
import json
import os
from pathlib import Path
import sys
import time

for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(key, '1')

import numpy as np
import torch
from torch.nn import functional as F

PROJECT_FILES = Path(__file__).resolve().parents[1]
ROOT = PROJECT_FILES.parent
sys.path.insert(0, str(PROJECT_FILES))

from agents.common import collect_versions, load_config, make_stack_config
from agents.three_cube_recurrent import RecurrentController, RecurrentStackActor
from environments.scripted_policy import PHASES, ScriptedStackPolicy
from environments.stacking_env import sample_start
from environments.three_cube_env import ThreeCubeEnv
from scripts.evaluate_three_cubes import CONFIG, run_episode, sha256, summarize, write_json

SETS = PROJECT_FILES / 'evaluation/three-cube-recurrent-pilot-v1'
_ENV = _CONTROLLER = None


def contexts(seed, count):
    cfg = make_stack_config(load_config(CONFIG)['env'])
    rng = np.random.default_rng(seed)
    rows = []
    while len(rows) < count:
        a = sample_start(cfg, rng)
        b = sample_start(cfg, rng)[:7]
        if min(np.linalg.norm(b[:2] - a[:2]), np.linalg.norm(b[:2] - a[7:9])) < cfg.min_cube_separation:
            continue
        rows.append({'id': len(rows), 'first_pose': a.tolist(), 'third_pose': b.tolist()})
    return rows


def prepare():
    SETS.mkdir(parents=True, exist_ok=False)
    for label, seed, count in [('development', 20261219, 40), ('locked', 20261220, 100)]:
        write_json(SETS / f'{label}.json', {'seed': seed, 'contexts': contexts(seed, count),
                                          'config_sha256': sha256(CONFIG)})


def worker_init(checkpoint):
    global _ENV, _CONTROLLER
    torch.set_num_threads(1)
    _ENV = ThreeCubeEnv(config=make_stack_config(load_config(CONFIG)['env']))
    _CONTROLLER = RecurrentController.load(checkpoint) if checkpoint else None


def collect_episode(task):
    context, beta, mix_seed = task
    rng = np.random.default_rng(mix_seed)
    env = _ENV
    obs, _ = env.reset(options={'movable_pose': context['first_pose'],
                                 'third_pose': context['third_pose']})
    expert = ScriptedStackPolicy(env.config)
    segments, successes = [], []
    for placement in range(2):
        expert.reset()
        if _CONTROLLER:
            _CONTROLLER.reset()
        observations, labels, phases = [], [], []
        for _ in range(env.config.max_steps):
            observations.append(obs.copy())
            phases.append(PHASES.index(expert.phase))
            teacher = expert.act(obs)
            labels.append(np.clip(teacher, -1, 1))
            student = _CONTROLLER(obs) if _CONTROLLER else teacher
            action = teacher if rng.random() < beta else student
            obs, _, done, truncated, info = env.step(action)
            if done or truncated:
                break
        segments.append({'observations': np.asarray(observations, dtype=np.float32),
                         'actions': np.asarray(labels, dtype=np.float32),
                         'phases': np.asarray(phases, dtype=np.int64)})
        successes.append(bool(info['is_success']))
        if not info['is_success']:
            break
        if placement == 0:
            obs = env.begin_second_placement()
    return {'context_id': context['id'], 'segments': segments,
            'both_placements_succeeded': len(successes) == 2 and all(successes),
            'failure': info.get('failure'), 'terminal': info['stack']}


def collect(rows, workers, checkpoint=None, beta=1.0, mix_seed=0):
    started = time.perf_counter()
    records = []
    tasks = [(r, beta, mix_seed + i) for i, r in enumerate(rows)]
    with concurrent.futures.ProcessPoolExecutor(
            max_workers=workers, initializer=worker_init, initargs=(checkpoint,)) as pool:
        for i, record in enumerate(pool.map(collect_episode, tasks, chunksize=1), 1):
            records.append(record)
            if i % 25 == 0 or i == len(rows):
                print(f'COLLECT {i}/{len(rows)} placements_success={sum(r["both_placements_succeeded"] for r in records)} '
                      f'elapsed={time.perf_counter()-started:.1f}s', flush=True)
    return records


def save_corpus(directory, records, source_contexts, seed, beta):
    directory.mkdir(parents=True, exist_ok=False)
    arrays = {}
    metadata = []
    for record in records:
        item = {k: v for k, v in record.items() if k != 'segments'}
        for j, segment in enumerate(record['segments']):
            for name, value in segment.items():
                arrays[f'episode{record["context_id"]}_placement{j}_{name}'] = value
        metadata.append(item)
    np.savez_compressed(directory / 'demonstrations.npz', **arrays)
    write_json(directory / 'metadata.json', {'pose_seed': seed, 'beta': beta,
               'contexts': source_contexts, 'episodes': metadata,
               'dataset_sha256': sha256(directory / 'demonstrations.npz')})


def score(controller, rows, path):
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    env = ThreeCubeEnv(config=make_stack_config(load_config(CONFIG)['env']))
    records = []
    try:
        for context in rows:
            records.append(run_episode(env, context, controller, controller))
    finally:
        env.close()
        torch.set_num_threads(previous_threads)
    result = summarize(records)
    write_json(path, {'summary': result, 'episodes': records})
    print(f'EVAL {path.name} towers={result["successes"]}/{len(records)} '
          f'first={result["first_placement_successes"]} second={result["second_placement_successes"]}', flush=True)
    return result


def fit(controller, sequences, validation, epochs, history, round_id, checkpoint, dev_rows,
        results, deadline, snapshot_epochs=()):
    torch.set_num_threads(4)
    net = controller.network
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3 if round_id == 0 else 3e-4)
    rng = np.random.default_rng(20261224 + round_id)
    datasets = []
    for source in (sequences, validation):
        datasets.append([(torch.from_numpy(controller.normalize_obs(s['observations'])),
                          torch.from_numpy(s['actions']), torch.from_numpy(s['phases'])) for s in source])

    def batch_loss(batch):
        lengths = [len(x[0]) for x in batch]
        length = max(lengths)
        x = torch.zeros(len(batch), length, 51)
        y = torch.zeros(len(batch), length, 4)
        phases = torch.zeros(len(batch), length, dtype=torch.int64)
        mask = torch.zeros(len(batch), length)
        for i, ((a, b, c), n) in enumerate(zip(batch, lengths)):
            x[i, :n], y[i, :n], phases[i, :n], mask[i, :n] = a, b, c, 1
        prediction, phase_logits, _ = net(x)
        xyz = (prediction[:, :, :3] - y[:, :, :3]).square().mean(dim=-1)
        grip = F.binary_cross_entropy_with_logits(prediction[:, :, 3], (y[:, :, 3] + 1) / 2,
                                                  reduction='none')
        phase = F.cross_entropy(phase_logits.reshape(-1, len(PHASES)), phases.reshape(-1),
                                reduction='none').reshape_as(mask)
        return ((xyz + .25 * grip + .05 * phase) * mask).sum() / mask.sum()

    with history.open('a', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['round', 'epoch', 'train_loss', 'validation_loss'])
        if handle.tell() == 0:
            writer.writeheader()
        for epoch in range(1, epochs + 1):
            net.train()
            order = rng.permutation(len(datasets[0]))
            losses = []
            for start in range(0, len(order), 16):
                batch = [datasets[0][i] for i in order[start:start + 16]]
                loss = batch_loss(batch)
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite recurrent loss')
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
                optimizer.step()
                losses.append(float(loss))
            net.eval()
            with torch.no_grad():
                val_loss = np.mean([float(batch_loss(datasets[1][i:i + 16]))
                                    for i in range(0, len(datasets[1]), 16)])
            row = {'round': round_id, 'epoch': epoch, 'train_loss': float(np.mean(losses)),
                   'validation_loss': float(val_loss)}
            writer.writerow(row)
            handle.flush()
            print('TRAIN', json.dumps(row), flush=True)
            controller.save(checkpoint)
            if epoch in snapshot_epochs:
                controller.save(checkpoint.with_name(f'round{round_id}-epoch{epoch}.pt'))
            if epoch % 10 == 0 or epoch == epochs or time.perf_counter() >= deadline:
                score(controller, dev_rows, results / f'development-round{round_id}-epoch{epoch}.json')
            if time.perf_counter() >= deadline:
                print('TIME_BUDGET_REACHED', flush=True)
                break
    net.eval()


def run(output, results, workers=4, demo_count=400, max_minutes=90):
    began = time.perf_counter()
    deadline = began + max_minutes * 60
    output.mkdir(parents=True, exist_ok=False)
    results.mkdir(parents=True, exist_ok=False)
    dev_path, test_path = SETS / 'development.json', SETS / 'locked.json'
    dev_rows = json.loads(dev_path.read_text())['contexts']
    metadata = {'method': 'recurrent_behavior_cloning_with_dagger', 'model_seed': 0,
                'architecture': '51 inputs -> GRU128 -> xyz/gripper heads and auxiliary expert-phase head',
                'loss': 'xyz MSE + 0.25 gripper BCE + 0.05 expert-phase cross-entropy',
                'normalization': 'fresh training-episode-only moments, frozen through DAgger, clip10',
                'original_ppo_weights_used': False, 'controller_assistance': 'pair selection, memory reset per placement, post-success withdrawal',
                'demo_pose_seed': 20261218, 'development_sha256': sha256(dev_path),
                'locked_sha256': sha256(test_path), 'config_sha256': sha256(CONFIG),
                'max_minutes': max_minutes, 'workers': workers, 'runtime': collect_versions()}
    write_json(results / 'metadata.json', metadata)
    write_json(output / 'metadata.json', metadata)
    rows = contexts(20261218, demo_count)
    records = collect(rows, workers)
    save_corpus(output / 'expert-demonstrations', records, rows, 20261218, 1.0)
    kept = [r for r in records if r['both_placements_succeeded']]
    expert_rate = len(kept) / len(records)
    if expert_rate < .75 or len(kept) < 20:
        raise ValueError(f'Expert data gate failed: {len(kept)}/{len(records)} complete placements')
    order = np.random.default_rng(20261224).permutation(len(kept))
    validation_ids = set(order[:max(1, int(.2 * len(kept)))])
    train = [s for i, r in enumerate(kept) if i not in validation_ids for s in r['segments']]
    validation = [s for i, r in enumerate(kept) if i in validation_ids for s in r['segments']]
    observations = np.concatenate([s['observations'] for s in train])
    torch.manual_seed(0)
    controller = RecurrentController(RecurrentStackActor(), observations.mean(axis=0, dtype=np.float64),
                                      observations.var(axis=0, dtype=np.float64))
    checkpoint = output / 'latest_model.pt'
    controller.save(checkpoint)
    metadata.update(expert_collection_successes=len(kept), expert_collection_episodes=len(records),
                    supervised_train_sequences=len(train), supervised_validation_sequences=len(validation),
                    target_z_mean=float(controller.mean[31]), target_z_std=float(np.sqrt(controller.var[31]+1e-8)),
                    split_seed=20261224, split_unit='whole original tower episode',
                    validation_context_ids=[kept[i]['context_id'] for i in sorted(validation_ids)])
    write_json(results / 'metadata.json', metadata)
    write_json(output / 'metadata.json', metadata)
    initial = score(controller, dev_rows, results / 'development-untrained.json')
    fit(controller, train, validation, 40, results / 'training.csv', 0, checkpoint,
        dev_rows, results, deadline)
    dev = score(controller, dev_rows, results / 'development-round0-final.json')
    completed_rounds = 0
    for round_id, beta in enumerate((.5, .25, .1), 1):
        if dev['success_rate'] >= .80 or time.perf_counter() >= deadline:
            break
        seed = 20261220 + round_id
        rows = contexts(seed, 100)
        added = collect(rows, workers, str(checkpoint.resolve()), beta, mix_seed=round_id * 10000)
        save_corpus(output / f'dagger-round{round_id}', added, rows, seed, beta)
        # DAgger retains expert labels from failed student trajectories as corrections.
        train.extend(s for r in added for s in r['segments'])
        fit(controller, train, validation, 20, results / 'training.csv', round_id, checkpoint,
            dev_rows, results, deadline)
        dev = score(controller, dev_rows, results / f'development-round{round_id}-final.json')
        completed_rounds = round_id
    # Lock the final checkpoint before the one-time held-out evaluation.
    final = output / 'final_model.pt'
    controller.save(final)
    write_json(results / 'final-checkpoint.json', {'path': str(final.resolve()), 'sha256': sha256(final),
               'completed_dagger_rounds': completed_rounds, 'development': dev})
    test_rows = json.loads(test_path.read_text())['contexts']
    test = score(RecurrentController.load(final), test_rows, results / 'locked-test.json')
    summary = {'status': 'complete', 'method': metadata['method'], 'model_seed': 0,
               'wall_seconds': time.perf_counter()-began, 'completed_dagger_rounds': completed_rounds,
               'expert_collection_success_rate': expert_rate, 'development': dev, 'locked_test': test,
               'declared_80pct_test_threshold_passes': test['success_rate'] >= .80,
               'interpretation': 'One-seed exploratory recurrent imitation extension; not an equal-budget PPO comparison.'}
    write_json(results / 'summary.json', summary)
    print('FINAL', json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--results-dir', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--demo-count', type=int, default=400)
    parser.add_argument('--max-minutes', type=float, default=90)
    args = parser.parse_args()
    if args.prepare:
        prepare()
    else:
        if args.output_dir is None or args.results_dir is None:
            parser.error('--output-dir and --results-dir are required')
        run(args.output_dir, args.results_dir, args.workers, args.demo_count, args.max_minutes)


if __name__ == '__main__':
    main()
