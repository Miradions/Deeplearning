"""Fit a fresh SB3 actor to scripted demonstrations, then evaluate imitation alone.

No PPO updates or source PPO weights are used. Episode-wise supervised validation
is separate from closed-loop policy validation; neither is an untouched final test.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_key, '1')

import numpy as np
import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agents.common import collect_versions, load_config, load_eval_set, make_env_fn, make_stack_config, write_json
from agents.evaluate import evaluate_run
from agents.train_ppo import repo_path

SPLIT_SEED = 20261127


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def same_pose(a, b, tolerance=1e-6):
    """Compare physical starts (movable xyz, quaternion up to sign, optional target xy)."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return False
    return bool(np.allclose(a[:3], b[:3], atol=tolerance, rtol=0)
                and (np.allclose(a[3:7], b[3:7], atol=tolerance, rtol=0)
                     or np.allclose(a[3:7], -b[3:7], atol=tolerance, rtol=0))
                and np.allclose(a[7:], b[7:], atol=tolerance, rtol=0))


def load_demonstrations(dataset_dir, drop_failed=False):
    """Validate data/provenance and enforce disjoint demo/evaluation reset poses.

    With ``drop_failed`` the transitions of unsuccessful or non-placed expert episodes are
    excluded from both supervised splits (they stay in the saved corpus and are reported);
    otherwise any such episode is an error, as in the original protocol.
    """
    dataset = repo_path(dataset_dir)
    config = load_config(dataset / 'config.yaml')
    metadata = json.loads((dataset / 'metadata.json').read_text(encoding='utf-8'))
    # Collector config_sha256 describes the original template bytes, which need
    # not match its reserialized dataset config.yaml. Hash the saved config for
    # our provenance below; validate saved-artifact digests when supplied.
    for key, path in [('dataset_sha256', dataset / 'demonstrations.npz'),
                      ('saved_config_sha256', dataset / 'config.yaml')]:
        if key in metadata and metadata[key] != file_hash(path):
            raise ValueError(f'{key} does not match the actual dataset artifact')
    env_config = make_stack_config(config['env'])
    if env_config.action_mode != 'ee' or env_config.task != 'stack':
        raise ValueError('This BC protocol requires the four-action stacking environment')
    if make_stack_config(metadata['env_config']) != env_config:
        raise ValueError('Dataset metadata and configuration have different environments')
    if not config['normalize'].get('norm_obs'):
        raise ValueError('BC protocol requires observation normalization')
    if config['normalize'].get('norm_reward'):
        raise ValueError('BC protocol does not normalize rewards')
    with np.load(dataset / 'demonstrations.npz', allow_pickle=False) as arrays:
        required = {'observations', 'actions', 'episode_ids', 'phases'}
        if not required.issubset(arrays.files):
            raise ValueError(f'Dataset needs arrays {sorted(required)}')
        observations, actions = arrays['observations'].copy(), arrays['actions'].copy()
        episode_ids, phases = arrays['episode_ids'].copy(), arrays['phases'].copy()
    n = len(observations)
    if observations.dtype != np.float32 or observations.shape != (n, 51) or not n:
        raise ValueError('observations must be nonempty float32 (N, 51)')
    if actions.dtype != np.float32 or actions.shape != (n, 4):
        raise ValueError('actions must be float32 (N, 4)')
    if episode_ids.dtype != np.int32 or episode_ids.shape != (n,):
        raise ValueError('episode_ids must be int32 (N,)')
    if phases.shape != (n,) or phases.dtype.kind != 'U':
        raise ValueError('phases must be a Unicode array (N,)')
    if not np.isfinite(observations).all() or not np.isfinite(actions).all():
        raise ValueError('Dataset contains nonfinite observations/actions')
    if np.any(np.abs(actions) > 1 + 1e-6):
        raise ValueError('Expert actions must be within [-1, 1]')
    episodes = metadata['episodes']
    if not isinstance(episodes, list) or len(episodes) < 2:
        raise ValueError('At least two successful demonstration episodes are required')
    ids = [e.get('episode_id', index) for index, e in enumerate(episodes)]
    if len(set(ids)) != len(ids) or set(ids) != set(np.unique(episode_ids).tolist()):
        raise ValueError('Metadata episode IDs must uniquely cover all transition IDs')
    if metadata.get('collection_transitions') != n:
        raise ValueError('collection_transitions must equal the saved transition count')
    eval_path = repo_path(config['eval']['path'])
    if 'validation_sha256' in metadata and metadata['validation_sha256'] != file_hash(eval_path):
        raise ValueError('Policy-validation set differs from the dataset exclusion source')
    eval_data = load_eval_set(eval_path)
    from environments.stacking_env import split_start

    def as_start(p):
        movable, target = split_start(env_config, p)
        return np.concatenate([movable, target[:2]])
    eval_poses = np.vstack([as_start(p) for p in [*eval_data['poses'], eval_data['nominal_pose']]])
    dropped = []
    for episode_id, episode in zip(ids, episodes):
        failed = episode.get('success') is not True or episode.get('expert_placement') != 'placed'
        if failed and drop_failed:
            dropped.append(int(episode_id))
        elif episode.get('success') is not True:
            raise ValueError(f'Expert episode {episode_id} did not succeed')
        elif episode.get('expert_placement') != 'placed':
            raise ValueError(f'Expert episode {episode_id} was not a verified place')
        if episode.get('steps') != int(np.sum(episode_ids == episode_id)):
            raise ValueError(f'Episode {episode_id} length does not match saved transitions')
        pose = np.asarray(episode['pose'], dtype=float)
        if pose.shape not in ((7,), (9,)) or not np.isfinite(pose).all() or not np.isclose(np.linalg.norm(pose[3:7]), 1., atol=1e-5):
            raise ValueError(f'Invalid reset pose for episode {episode_id}')
        if any(same_pose(as_start(pose), candidate) for candidate in eval_poses):
            raise ValueError(f'Demonstration episode {episode_id} overlaps a policy-evaluation reset pose')
    # Same split across all model seeds, with entire episodes kept together.
    kept = [i for i in ids if int(i) not in set(dropped)]
    if len(kept) < 2:
        raise ValueError('At least two successful demonstration episodes are required')
    ordered = np.random.default_rng(SPLIT_SEED).permutation(np.asarray(sorted(kept)))
    validation_count = min(len(kept) - 1, max(1, int(round(.2 * len(kept)))))
    val_ids, train_ids = ordered[:validation_count], ordered[validation_count:]
    train_mask, val_mask = np.isin(episode_ids, train_ids), np.isin(episode_ids, val_ids)
    assert train_mask.any() and val_mask.any() and not np.any(train_mask & val_mask)
    return dict(dataset=dataset, config=config, metadata=metadata, env_config=env_config,
                eval_path=eval_path, observations=observations, actions=actions,
                train_mask=train_mask, val_mask=val_mask,
                train_ids=sorted(int(i) for i in train_ids), val_ids=sorted(int(i) for i in val_ids),
                dropped_failed_ids=dropped)


# Optional minimum standard deviation per observation group, in physical units.
# Chosen so only inputs that are (nearly) constant in the flat expert data change;
# e.g. a 0.02 quaternion-component floor puts the +-10 clip near 23 degrees of tilt
# instead of under one degree. All other groups keep their fitted statistics.
PHYSICAL_STD_FLOORS = {
    'arm_qpos': .01, 'arm_qvel': .05, 'gripper_opening': .02, 'pinch_pos': .002,
    'cube_pos': .002, 'cube_quat': .02, 'cube_linvel': .01, 'cube_angvel': .1,
    'target_pos': .002, 'pinch_to_cube': .002, 'cube_to_goal': .002, 'contacts': .05,
    'joint_lead': .01, 'pinch_lead': .002,
}


def apply_std_floor(obs_rms, floors=PHYSICAL_STD_FLOORS):
    """Raise per-input variance to at least floor**2; return the changed inputs."""
    from environments.stacking_env import OBS_LAYOUT
    if set(floors) != set(OBS_LAYOUT):
        raise ValueError('Standard-deviation floors must cover every observation group')
    minimum = np.zeros_like(obs_rms.var)
    for group, part in OBS_LAYOUT.items():
        minimum[part] = floors[group]
    before = np.sqrt(obs_rms.var).copy()
    obs_rms.var = np.maximum(obs_rms.var, np.square(minimum))
    changed = np.flatnonzero(before < minimum)
    return [dict(index=int(i), group=next(g for g, s in OBS_LAYOUT.items() if s.start <= i < s.stop),
                 fitted_std=float(before[i]), floored_std=float(minimum[i])) for i in changed]


def raw_actor_mean(policy, observations):
    """Actor forward pass without clipping, sampling, log_std or critic fitting."""
    features = policy.extract_features(observations)
    if not policy.share_features_extractor:
        features = features[0]
    return policy.action_net(policy.mlp_extractor.forward_actor(features))


def actor_parameters(policy):
    """Train only the actor path; leave Gaussian variance and critic untouched."""
    for parameter in policy.parameters():
        parameter.requires_grad_(False)
    modules = [policy.mlp_extractor.policy_net, policy.action_net, policy.pi_features_extractor]
    parameters = []
    seen = set()
    for module in modules:
        for parameter in module.parameters():
            if id(parameter) not in seen:
                parameter.requires_grad_(True)
                parameters.append(parameter)
                seen.add(id(parameter))
    return parameters


def mean_squared_error(policy, observations, targets, batch_size=4096):
    total = 0.
    policy.set_training_mode(False)
    with torch.no_grad():
        for start in range(0, len(observations), batch_size):
            prediction = raw_actor_mean(policy, observations[start:start + batch_size])
            total += float(torch.square(prediction - targets[start:start + batch_size]).sum())
    return total / targets.numel()


def mse_by_action(policy, observations, targets, batch_size=4096):
    """Return mean squared error for dx, dy, dz and gripper separately."""
    squared = torch.zeros(targets.shape[1], dtype=torch.float64)
    policy.set_training_mode(False)
    with torch.no_grad():
        for start in range(0, len(observations), batch_size):
            prediction = raw_actor_mean(policy, observations[start:start + batch_size])
            squared += torch.square(prediction - targets[start:start + batch_size]).sum(dim=0).double().cpu()
    return (squared / len(observations)).tolist()


def train_bc(dataset_dir, *, seed, epochs=40, batch_size=256, learning_rate=.001, run_dir=None,
             obs_std_floor='none', drop_failed_demos=False):
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError('seed must be a uint32 integer')
    if obs_std_floor not in ('none', 'physical'):
        raise ValueError("obs-std-floor must be 'none' or 'physical'")
    if type(epochs) is not int or epochs <= 0 or type(batch_size) is not int or batch_size <= 0:
        raise ValueError('epochs and batch-size must be positive integers')
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError('learning-rate must be positive and finite')
    data = load_demonstrations(dataset_dir, drop_failed=drop_failed_demos)
    dataset, env_config = data['dataset'], data['env_config']
    config = copy.deepcopy(data['config'])
    config['name'] = 'behavior_cloning_expert_' + data['config'].get('name', 'stack') + ('_stdfloor' if obs_std_floor == 'physical' else '')
    policy_kwargs = dict(config['ppo'].get('policy_kwargs', {}))
    if policy_kwargs.get('net_arch', [64, 64]) != [64, 64]:
        raise ValueError('Declared BC baseline uses net_arch [64, 64]')
    policy_kwargs.update(net_arch=[64, 64], log_std_init=0.)
    config['ppo']['policy_kwargs'] = policy_kwargs
    stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output = repo_path(run_dir) if run_dir else repo_path(config['train'].get('output_dir', 'runs')) / f'bc_seed{seed}_{stamp}'
    output.mkdir(parents=True, exist_ok=False)
    (output / 'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
    (output / 'eval_set.json').write_bytes(data['eval_path'].read_bytes())
    hashes = {name: file_hash(dataset / name) for name in ('demonstrations.npz', 'metadata.json', 'config.yaml')}
    metadata = dict(method='behavior_cloning', seed=seed, started_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                    versions=collect_versions(), dataset=str(dataset), dataset_sha256=hashes,
                    dataset_seed=data['metadata']['dataset_seed'],
                    dataset_collection_transitions=data['metadata']['collection_transitions'],
                    split_seed=SPLIT_SEED, supervised_validation_fraction=.2,
                    train_episode_ids=data['train_ids'], validation_episode_ids=data['val_ids'],
                    train_transitions=int(data['train_mask'].sum()), validation_transitions=int(data['val_mask'].sum()),
                    epochs_requested=epochs, batch_size=batch_size, learning_rate=learning_rate,
                    eval_sha256=file_hash(data['eval_path']),
                    observation_statistics='fresh; fitted once on supervised-training transitions only; frozen afterwards',
                    observation_std_floor=obs_std_floor,
                    drop_failed_demos=bool(drop_failed_demos),
                    dropped_failed_demo_episode_ids=data['dropped_failed_ids'],
                    observation_std_floor_values=(PHYSICAL_STD_FLOORS if obs_std_floor == 'physical' else None),
                    action_objective='MSE of raw Gaussian actor mean against expert actions',
                    variance='log_std frozen at zero (standard deviation one); deterministic evaluation',
                    critic='fresh, untrained and frozen', ppo_environment_interactions=0,
                    template_training_settings_not_executed=True,
                    ppo_configuration_role='serialization/transfer template only; PPO.learn is never called',
                    reset_pose_exclusion='all demonstration poses checked against policy-validation and nominal poses at 1e-6 tolerance; quaternion signs equivalent')
    write_json(output / 'metadata.json', metadata)
    print(f'RUN_DIR={output}', flush=True)
    torch.set_num_threads(1)
    began = time.perf_counter()
    normalized = model = None
    updates, completed_epochs = 0, 0
    status = 'failed'
    evaluation = None
    final_metrics = {}
    try:
        normalized = VecNormalize(DummyVecEnv([make_env_fn(env_config)]),
                                  gamma=config['ppo'].get('gamma', .99), **config['normalize'])
        normalized.obs_rms.update(data['observations'][data['train_mask']])
        if obs_std_floor == 'physical':
            floored = apply_std_floor(normalized.obs_rms)
            metadata['observation_std_floor_changed_inputs'] = floored
            write_json(output / 'metadata.json', metadata)
            print('STD_FLOOR_CHANGED=', [(f['index'], f['group']) for f in floored], flush=True)
        normalized.training = False
        normalized.norm_reward = False
        initial_stats = (normalized.obs_rms.mean.copy(), normalized.obs_rms.var.copy(), float(normalized.obs_rms.count))
        options = dict(config['ppo'])
        model = PPO('MlpPolicy', normalized, device='cpu', seed=seed, verbose=0, **options)
        parameters = actor_parameters(model.policy)
        frozen = {name: parameter.detach().clone() for name, parameter in model.policy.named_parameters() if not parameter.requires_grad}
        optimizer = torch.optim.Adam(parameters, lr=learning_rate)
        x = torch.from_numpy(normalized.normalize_obs(data['observations']).astype(np.float32))
        y = torch.from_numpy(data['actions'])
        train_indices = np.flatnonzero(data['train_mask'])
        val_indices = np.flatnonzero(data['val_mask'])
        rng = np.random.default_rng(seed)
        import csv
        with (output / 'bc_history.csv').open('x', newline='', encoding='utf-8') as handle:
            fields = ['epoch', 'optimizer_updates', 'train_mse', 'heldout_episode_mse', 'elapsed_seconds']
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for epoch in range(epochs + 1):
                if epoch:
                    model.policy.set_training_mode(True)
                    order = rng.permutation(train_indices)
                    for start in range(0, len(order), batch_size):
                        batch = order[start:start + batch_size]
                        prediction = raw_actor_mean(model.policy, x[batch])
                        loss = torch.square(prediction - y[batch]).mean()
                        if not torch.isfinite(loss):
                            raise ValueError('Nonfinite BC loss')
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()
                        updates += 1
                    completed_epochs = epoch
                row = dict(epoch=epoch, optimizer_updates=updates,
                           train_mse=mean_squared_error(model.policy, x[train_indices], y[train_indices]),
                           heldout_episode_mse=mean_squared_error(model.policy, x[val_indices], y[val_indices]),
                           elapsed_seconds=time.perf_counter() - began)
                writer.writerow(row)
                handle.flush()
                print(row, flush=True)
        train_errors = mse_by_action(model.policy, x[train_indices], y[train_indices])
        val_errors = mse_by_action(model.policy, x[val_indices], y[val_indices])
        final_metrics = dict(train_mse_by_action_xyz_gripper=train_errors,
                             heldout_mse_by_action_xyz_gripper=val_errors,
                             train_xyz_mse=float(np.mean(train_errors[:3])), train_gripper_mse=train_errors[3],
                             heldout_xyz_mse=float(np.mean(val_errors[:3])), heldout_gripper_mse=val_errors[3])
        for name, parameter in model.policy.named_parameters():
            if name in frozen and not torch.equal(parameter.detach(), frozen[name]):
                raise RuntimeError(f'Frozen parameter changed: {name}')
        if (not np.array_equal(normalized.obs_rms.mean, initial_stats[0])
                or not np.array_equal(normalized.obs_rms.var, initial_stats[1])
                or normalized.obs_rms.count != initial_stats[2]):
            raise RuntimeError('Normalization changed during BC')
        assert model.num_timesteps == 0
        model.save(output / 'final_model')
        normalized.save(str(output / 'vecnormalize.pkl'))
        # Closed-loop validation happens only after the fixed epoch budget, with
        # frozen statistics. It does not select a checkpoint or stop fitting.
        evaluation = evaluate_run(output, output=output / 'evaluation.json')
        status = 'complete'
    except KeyboardInterrupt:
        status = 'interrupted'
        raise
    finally:
        if model is not None:
            model.save(output / 'final_model')
            normalized.save(str(output / 'vecnormalize.pkl'))
        write_json(output / 'summary.json', dict(
            method='behavior_cloning', status=status, epochs_completed=completed_epochs,
            epochs_requested=epochs, optimizer_updates=updates, ppo_timesteps=0,
            ppo_training_environment_interactions=0,
            dataset_collection_interactions=data['metadata']['collection_transitions'],
            supervised_train_transitions=int(data['train_mask'].sum()),
            supervised_validation_transitions=int(data['val_mask'].sum()),
            policy_validation_pose_interactions_excluding_nominal=(sum(e['steps'] for e in evaluation['episodes']) if evaluation else None),
            nominal_policy_validation_run=bool(evaluation),
            validation_success_rate=(evaluation['summary']['success_rate'] if evaluation else None),
            wall_seconds=time.perf_counter() - began, run_dir=str(output), **final_metrics))
        if normalized is not None:
            normalized.close()
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset_dir', type=Path)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--learning-rate', type=float, default=.001)
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--drop-failed-demos', action='store_true',
                        help='exclude unsuccessful expert episodes from fitting (reported in metadata)')
    parser.add_argument('--obs-std-floor', choices=('none', 'physical'), default='none',
                        help="'physical' raises near-constant input spreads (default: unchanged baseline)")
    args = parser.parse_args()
    try:
        train_bc(args.dataset_dir, seed=args.seed, epochs=args.epochs, batch_size=args.batch_size,
                 learning_rate=args.learning_rate, run_dir=args.run_dir,
                 obs_std_floor=args.obs_std_floor, drop_failed_demos=args.drop_failed_demos)
    except (ValueError, KeyError, FileNotFoundError) as error:
        parser.error(str(error))
