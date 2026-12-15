"""Diagnostic: reuse a frozen two-cube policy for two placements without resetting physics."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_FILES = Path(__file__).resolve().parents[1]
ROOT = PROJECT_FILES.parent
sys.path.insert(0, str(PROJECT_FILES))

from agents.common import (collect_versions, load_config, make_env_fn, make_stack_config,
                           sb3_actor, write_json as _write_json)
from agents.inference import load_sb3_policy_for_inference
from agents.statistics import wilson
from environments.scripted_policy import ScriptedStackPolicy
from environments.stacking_env import OBS_LAYOUT, StackingEnv, sample_start
from environments.three_cube_env import ThreeCubeEnv

CONFIG = PROJECT_FILES / 'configs/bc_stack_both_yaw.yaml'
POSES = PROJECT_FILES / 'evaluation/three_cube_diagnostic_v1.json'
PROVENANCE = ROOT / 'results/actor-lr-ramp400-provenance-evaluation-63025330.json'


def write_json(path, payload):
    # Match the repository's LF JSON representation before hashing on Windows.
    _write_json(path, payload)
    path.write_bytes(path.read_bytes().replace(b'\r\n', b'\n'))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(path=POSES, n=30):
    """Fresh fixed diagnostic contexts; all three cubes are initially on the table."""
    if path.exists():
        raise FileExistsError(path)
    cfg = make_stack_config(load_config(CONFIG)['env'])
    rng = np.random.default_rng(20261217)
    contexts = []
    while len(contexts) < n:
        first = sample_start(cfg, rng)
        third = sample_start(cfg, rng)[:7]
        if min(np.linalg.norm(third[:2] - first[:2]),
               np.linalg.norm(third[:2] - first[7:9])) < cfg.min_cube_separation:
            continue
        contexts.append({'id': len(contexts), 'first_pose': first.tolist(), 'third_pose': third.tolist()})
    write_json(path, {'schema': 'three-cube-diagnostic-v1', 'seed': 20261217,
                      'config_sha256': sha256(CONFIG), 'contexts': contexts})


def load_contexts(path):
    data = json.loads(path.read_text(encoding='utf-8'))
    if (data.get('schema') != 'three-cube-diagnostic-v1' or data.get('seed') != 20261217
            or data.get('config_sha256') != sha256(CONFIG) or len(data.get('contexts', [])) != 30):
        raise ValueError('Diagnostic set schema, config hash, seed or context count mismatch')
    cfg = make_stack_config(load_config(CONFIG)['env'])
    for i, row in enumerate(data['contexts']):
        a, b = np.asarray(row['first_pose']), np.asarray(row['third_pose'])
        if (row['id'] != i or a.shape != (9,) or b.shape != (7,)
                or not np.isfinite(np.r_[a, b]).all()
                or not np.isclose(np.linalg.norm(a[3:7]), 1)
                or not np.isclose(np.linalg.norm(b[3:7]), 1)):
            raise ValueError('Invalid diagnostic context')
        positions = [a[:2], a[7:9], b[:2]]
        if min(np.linalg.norm(positions[j] - positions[k])
               for j in range(3) for k in range(j)) < cfg.min_cube_separation:
            raise ValueError('Overlapping diagnostic context')
    return data['contexts']


def resolve_policy(provenance, run_dir=None, seed=1):
    if seed not in (0, 1, 2):
        raise ValueError('Policy seed must be 0, 1 or 2')
    records = json.loads(provenance.read_text(encoding='utf-8'))
    record, = [r for r in records['candidate_records']
               if r['role'] == 'candidate_actor_lr_ramp400' and r['seed'] == seed]
    run = Path(run_dir) if run_dir else Path(record['run_dir'])
    if run_dir is None and not run.is_dir():
        run = ROOT / 'runs' / run.name
    hashes = {}
    for name in ('final_model.zip', 'vecnormalize.pkl'):
        path = run / name
        if not path.is_file():
            raise FileNotFoundError(f'Trained ramp400 seed{seed} artifact unavailable: {path}')
        hashes[name] = sha256(path)
        if hashes[name] != record['artifacts'][name]['sha256']:
            raise ValueError(f'Checkpoint provenance mismatch: {path}')
    config = load_config(run / 'config.yaml')
    if config['env'] != load_config(CONFIG)['env']:
        raise ValueError('Saved policy environment differs from the declared diagnostic config')
    return run, {'label': f'ramp400_s{seed}', 'run_dir': str(run), 'artifacts': hashes,
                 'provenance_sha256': sha256(provenance)}


def run_episode(env, context, actor=None, normalizer=None):
    """Actor None means the scripted expert; never used as learned-policy evidence."""
    options = {'movable_pose': context['first_pose']}
    tower = isinstance(env, ThreeCubeEnv)
    if tower:
        options['third_pose'] = context['third_pose']
    obs, _ = env.reset(options=options)
    expert = ScriptedStackPolicy(env.config) if actor is None else None
    placements = []
    for placement in range(2 if tower else 1):
        target_input = obs[OBS_LAYOUT['target_pos']].tolist()
        normalized_target = (normalizer.normalize_obs(obs)[OBS_LAYOUT['target_pos']].tolist()
                             if normalizer is not None else None)
        if expert:
            expert.reset()
        elif hasattr(actor, 'reset'):
            actor.reset()
        for _ in range(env.config.max_steps):
            action = expert.act(obs) if expert else actor(obs)
            obs, _reward, done, truncated, info = env.step(action)
            if done or truncated:
                break
        placements.append({'success': bool(info['is_success']), 'steps': env._nsteps,
                           'max_stage': int(info['ep_max_stage']),
                           'initial_target_xyz': target_input,
                           'initial_normalized_target_xyz': normalized_target,
                           'failure': info.get('failure'), 'terminal': info['stack']})
        if not info['is_success']:
            break
        if tower and placement == 0:
            obs = env.begin_second_placement()
    placed = len(placements) == (2 if tower else 1) and all(p['success'] for p in placements)
    verification = []
    if tower and placed:
        # Open and withdraw for a further second, preserving the physical scene.
        # Parent termination is deliberately bypassed for post-success verification.
        for _ in range(50):
            env._needs_reset = False
            dz = .35 if obs[OBS_LAYOUT['pinch_pos']][2] < .20 else 0.0
            obs, _, _, _, info = env.step(np.array([0, 0, dz, 1], dtype=np.float32))
            verification.append(bool(env.tower_status()['stable_now'] and not info.get('failure')))
    return {'context_id': context['id'], 'placements': placements,
            'both_placements_succeeded': bool(placed) if tower else None,
            'verification_stable_steps': sum(verification),
            'success': bool(placed and (not tower or len(verification) == 50 and all(verification))),
            'final_tower': env.tower_status() if tower else None}


def summarize(rows):
    n = len(rows)
    k = sum(r['success'] for r in rows)
    reached_second = sum(len(r['placements']) == 2 for r in rows)
    second_ok = sum(len(r['placements']) == 2 and r['placements'][1]['success'] for r in rows)
    return {'episodes': n, 'successes': k, 'success_rate': k / n, 'wilson95': wilson(k, n),
            'first_placement_successes': sum(r['placements'][0]['success'] for r in rows),
            'reached_second_placement': reached_second, 'second_placement_successes': second_ok,
            'second_success_given_first': second_ok / reached_second if reached_second else None}


def evaluate(output, actor_kind='policy', run_dir=None, pose_path=POSES, provenance=PROVENANCE,
             policy_seed=1):
    import torch
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    contexts = load_contexts(pose_path)
    cfg = make_stack_config(load_config(CONFIG)['env'])
    torch.set_num_threads(1)
    vec = None
    metadata = {'label': 'scripted_expert', 'engineering_feasibility_only': True}
    actor = None
    if actor_kind == 'policy':
        run, metadata = resolve_policy(provenance, run_dir, policy_seed)
        vec = VecNormalize.load(str(run / 'vecnormalize.pkl'), DummyVecEnv([make_env_fn(cfg)]))
        vec.training = False
        vec.norm_reward = False
        if not vec.norm_obs or vec.clip_obs != 10:
            raise ValueError('Unexpected saved observation normalization settings')
        actor = sb3_actor(load_sb3_policy_for_inference(run / 'final_model.zip'), vec)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'metadata.json', {'policy': metadata, 'poses_sha256': sha256(pose_path),
               'runtime': collect_versions(), 'training': False,
               'protocol': 'docs/three-cube-diagnostic.md'})
    all_rows = {}
    try:
        for label, factory in (('two_cubes', StackingEnv), ('three_cubes', ThreeCubeEnv)):
            env = factory(config=cfg)
            rows = []
            try:
                for context in contexts:
                    rows.append(run_episode(env, context, actor, vec))
                    print(f'{actor_kind} {label} context={context["id"]} success={rows[-1]["success"]}', flush=True)
                    write_json(output / f'{label}.json', rows)
            finally:
                env.close()
            all_rows[label] = summarize(rows)
        write_json(output / 'summary.json', {'actor': metadata, 'conditions': all_rows})
        return all_rows
    finally:
        if vec:
            vec.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--preflight', action='store_true',
                        help='verify the selected trained artifacts and fixed contexts without running episodes')
    parser.add_argument('--actor', choices=('expert', 'policy'), default='policy')
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument('--seed', type=int, choices=(0, 1, 2), default=1)
    seeds.add_argument('--all-seeds', action='store_true',
                       help='evaluate all three preregistered ramp400 final checkpoints')
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    if args.all_seeds and (args.run_dir or args.actor != 'policy'):
        parser.error('--all-seeds requires policy mode and resolves each run from provenance')
    if args.prepare:
        prepare()
    elif args.preflight:
        load_contexts(POSES)
        records = [resolve_policy(PROVENANCE, args.run_dir, s)[1]
                   for s in ((0, 1, 2) if args.all_seeds else (args.seed,))]
        print(json.dumps(records, indent=2))
    else:
        if args.output_dir is None:
            parser.error('--output-dir is required')
        if args.all_seeds:
            # Validate every run before starting the first policy evaluation.
            for seed in range(3):
                resolve_policy(PROVENANCE, seed=seed)
            args.output_dir.mkdir(parents=True, exist_ok=False)
            summaries = {}
            for seed in range(3):
                summaries[f'seed{seed}'] = evaluate(args.output_dir / f'seed{seed}', policy_seed=seed)
            report = {'by_seed': summaries,
                      'three_cube_seeds_ge_80pct': sum(
                          s['three_cubes']['success_rate'] >= .80 for s in summaries.values()),
                      'pooled_counts_descriptive': {
                          condition: {'successes': sum(s[condition]['successes'] for s in summaries.values()),
                                      'episodes': sum(s[condition]['episodes'] for s in summaries.values())}
                          for condition in ('two_cubes', 'three_cubes')},
                      'interpretation': 'The same 30 contexts are repeated across seeds; pooled counts are descriptive.'}
            write_json(args.output_dir / 'summary.json', report)
            print(json.dumps(report, indent=2))
        else:
            print(json.dumps(evaluate(args.output_dir, args.actor, args.run_dir,
                                      policy_seed=args.seed), indent=2))


if __name__ == '__main__':
    main()
