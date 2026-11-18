"""Read-only actor-error audit on the BC teacher dataset, grouped by context phase.

No environment rollout, fitting, checkpoint selection or source-file write occurs.
Teacher phase labels are used only to group outputs, never as policy inputs.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
import sys

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agents.common import load_config, make_env_fn, make_stack_config
from agents.train_bc import file_hash, load_demonstrations, raw_actor_mean
from agents.train_ppo import repo_path, source_files

ACTION_NAMES = ('dx', 'dy', 'dz', 'gripper')
ZERO_MOTION_THRESHOLD = 1e-4
FALSE_MOTION_THRESHOLDS = (.01, .05)


def describe(observations_preclip, prediction, actions, episode_ids, mask, *, clip_obs,
             norm_obs, release_aperture):
    """Descriptive, transition-weighted error metrics; no cause labels."""
    count = int(mask.sum())
    result = dict(transitions=count, episodes=int(len(np.unique(episode_ids[mask]))))
    if not count:
        result['metrics'] = None
        return result
    p, target = prediction[mask], actions[mask]
    error = p - target
    clipped = np.clip(p, -1., 1.)
    clipping = (np.abs(observations_preclip[mask]) > clip_obs) if norm_obs else np.zeros((count, 51), dtype=bool)
    grip = np.isclose(np.abs(target[:, 3]), 1., atol=1e-6, rtol=0)
    opened, closed = grip & (target[:, 3] > 0), grip & (target[:, 3] < 0)
    result.update(
        raw_mean_mse=float(np.mean(error ** 2)),
        raw_mean_mse_by_action=np.mean(error ** 2, axis=0).tolist(),
        raw_mean_signed_bias_by_action=np.mean(error, axis=0).tolist(),
        raw_mean_mae_by_action=np.mean(np.abs(error), axis=0).tolist(),
        raw_mean_error_p95_abs_by_action=np.quantile(np.abs(error), .95, axis=0).tolist(),
        clipped_mean_mse_by_action=np.mean((clipped - target) ** 2, axis=0).tolist(),
        mean_raw_prediction_by_action=np.mean(p, axis=0).tolist(),
        mean_teacher_action_by_action=np.mean(target, axis=0).tolist(),
        raw_mean_fraction_abs_ge_one_by_action=np.mean(np.abs(p) >= 1., axis=0).tolist(),
        gripper_pm_one_target_count=int(grip.sum()),
        gripper_wrong_sign_count=int(np.sum(grip & (np.sign(p[:, 3]) != np.sign(target[:, 3])))),
        gripper_wrong_sign_fraction=(float(np.mean(np.sign(p[grip, 3]) != np.sign(target[grip, 3]))) if grip.any() else None),
        teacher_open_count=int(opened.sum()), teacher_closed_count=int(closed.sum()),
        teacher_open_but_predicted_command_below_release_fraction=(float(np.mean(
            .5 * (1 + clipped[opened, 3]) < release_aperture)) if opened.any() else None),
        observation_fraction_values_beyond_clip=float(clipping.mean()),
        observation_fraction_rows_any_beyond_clip=float(clipping.any(axis=1).mean()),
        observation_fraction_beyond_clip_by_component=clipping.mean(axis=0).tolist(),
        observation_max_abs_preclip_by_component=np.max(np.abs(observations_preclip[mask]), axis=0).tolist(),
        motion_errors={},
    )
    for axis, name in enumerate(ACTION_NAMES[:3]):
        zero = np.abs(target[:, axis]) <= ZERO_MOTION_THRESHOLD
        nonzero = ~zero
        metrics = dict(teacher_near_zero_count=int(zero.sum()), teacher_nonzero_count=int(nonzero.sum()))
        metrics['mean_prediction_when_teacher_near_zero'] = float(np.mean(p[zero, axis])) if zero.any() else None
        metrics['mean_abs_prediction_when_teacher_near_zero'] = float(np.mean(np.abs(p[zero, axis]))) if zero.any() else None
        metrics['nonzero_target_sign_agreement_fraction'] = float(np.mean(
            np.sign(p[nonzero, axis]) == np.sign(target[nonzero, axis]))) if nonzero.any() else None
        for threshold in FALSE_MOTION_THRESHOLDS:
            metrics[f'fraction_abs_prediction_gt_{threshold:g}_when_teacher_near_zero'] = (
                float(np.mean(np.abs(p[zero, axis]) > threshold)) if zero.any() else None)
        result['motion_errors'][name] = metrics
    return result


def audit(run_dir, output):
    run = repo_path(run_dir)
    output = repo_path(output)
    if output.exists():
        raise ValueError(f'Refusing to overwrite {output}')
    metadata_path = run / 'metadata.json'
    metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
    if metadata.get('method') != 'behavior_cloning':
        raise ValueError('This audit requires a behavior_cloning run')
    data = load_demonstrations(metadata['dataset'], drop_failed=bool(metadata.get('drop_failed_demos', False)))
    dataset = data['dataset']
    expected_hashes = metadata.get('dataset_sha256', {})
    if not isinstance(expected_hashes, dict):
        raise ValueError('BC metadata must contain the recorded dataset artifact hashes')
    for name in ('demonstrations.npz', 'metadata.json', 'config.yaml'):
        if name not in expected_hashes or expected_hashes[name] != file_hash(dataset / name):
            raise ValueError(f'Dataset artifact differs from the BC training source: {name}')
    if metadata.get('train_episode_ids') != data['train_ids'] or metadata.get('validation_episode_ids') != data['val_ids']:
        raise ValueError('BC recorded split does not match the fixed episode split')
    config = load_config(run / 'config.yaml')
    cfg = make_stack_config(config['env'])
    if cfg != data['env_config']:
        raise ValueError('BC saved configuration differs from teacher environment')
    model_path, stats_path = source_files(run, transfer=False, checkpoint_steps=None)
    paths = {'model': model_path, 'normalizer': stats_path, 'run_metadata': metadata_path,
             'run_config': run / 'config.yaml', 'dataset': dataset / 'demonstrations.npz',
             'dataset_metadata': dataset / 'metadata.json', 'dataset_config': dataset / 'config.yaml'}
    hashes = {key: file_hash(path) for key, path in paths.items()}
    with np.load(dataset / 'demonstrations.npz', allow_pickle=False) as arrays:
        episode_ids = arrays['episode_ids'].copy()
        phases = arrays['phases'].copy()
    observations, actions = data['observations'], data['actions']
    torch.set_num_threads(1)
    base = DummyVecEnv([make_env_fn(cfg)])
    norm = None
    try:
        norm = VecNormalize.load(str(stats_path), base)
        norm.training = False
        norm.norm_reward = False
        stats = (norm.obs_rms.mean.copy(), norm.obs_rms.var.copy(), float(norm.obs_rms.count))
        if norm.norm_obs:
            preclip = (observations - stats[0]) / np.sqrt(stats[1] + norm.epsilon)
        else:
            preclip = observations.copy()
        model = PPO.load(str(model_path), device='cpu')
        model.policy.set_training_mode(False)
        predictions = []
        with torch.no_grad():
            for start in range(0, len(observations), 4096):
                x = norm.normalize_obs(observations[start:start + 4096].copy()).astype(np.float32)
                predictions.append(raw_actor_mean(model.policy, torch.from_numpy(x)).cpu().numpy())
        predictions = np.concatenate(predictions)
        if predictions.shape != actions.shape or not np.isfinite(predictions).all():
            raise ValueError('Actor returned nonfinite or incorrectly shaped predictions')
        report = dict(kind='bc_teacher_error_audit', run=str(run), dataset=str(dataset),
                      created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                      source_files={key: str(path) for key, path in paths.items()}, sha256=hashes,
                      model_num_timesteps=int(model.num_timesteps), action_order=list(ACTION_NAMES),
                      split_seed=metadata['split_seed'], train_episode_ids=data['train_ids'],
                      heldout_episode_ids=data['val_ids'], normalization_count=stats[2],
                      norm_obs=norm.norm_obs, clip_obs=float(norm.clip_obs),
                      gripper_release_aperture=float(cfg.release_aperture),
                      definitions=dict(
                          phase='recorded before expert.act(); phase may change inside act before its returned action',
                          weighting='transition-weighted within each phase/split, not an average of per-episode losses',
                          gripper_wrong_sign='sign(raw mean) differs from teacher sign for targets within 1e-6 of +1/-1; prediction zero counts as wrong',
                          near_zero_xyz_target_abs_le=ZERO_MOTION_THRESHOLD,
                          false_motion_prediction_abs_gt=list(FALSE_MOTION_THRESHOLDS),
                          sign_agreement='per-axis sign agreement only where abs(teacher action)>near-zero threshold; prediction zero disagrees',
                          normalization_clipping='abs(unclipped normalized value)>clip_obs; all teacher observations, not rollout inputs'),
                      warnings=[
                          'Teacher phase is grouping context only; it is never supplied as a policy input.',
                          'Labels are not causal failure classes or proof that an unobserved expert state is necessary.',
                          'Teacher-distribution MSE is not closed-loop stacking success; compounding errors and distribution shift are not measured here.',
                          'No environment reset/step, PPO training or checkpoint/statistics save is performed.',
                          'A small signed action bias can accumulate; these descriptive thresholds do not prove its cause.',
                      ], splits={})
        for label, mask in [('train', data['train_mask']), ('heldout', data['val_mask'])]:
            settings = dict(clip_obs=norm.clip_obs, norm_obs=norm.norm_obs, release_aperture=cfg.release_aperture)
            report['splits'][label] = dict(
                overall=describe(preclip, predictions, actions, episode_ids, mask, **settings),
                phases={str(phase): describe(preclip, predictions, actions, episode_ids,
                        mask & (phases == phase), **settings) for phase in sorted(np.unique(phases))})
        if (not np.array_equal(norm.obs_rms.mean, stats[0]) or not np.array_equal(norm.obs_rms.var, stats[1])
                or norm.obs_rms.count != stats[2]):
            raise RuntimeError('Frozen normalization unexpectedly changed')
        if any(file_hash(paths[key]) != digest for key, digest in hashes.items()):
            raise RuntimeError('A read-only audit source file changed during analysis')
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open('x', encoding='utf-8') as handle:
            json.dump(report, handle, indent=2)
            handle.write('\n')
        for split in ('train', 'heldout'):
            summary = report['splits'][split]['overall']
            print(f'{split}: N={summary["transitions"]} episodes={summary["episodes"]} '
                  f'raw_MSE={summary["raw_mean_mse"]:.6g} '
                  f'gripper_wrong_sign={summary["gripper_wrong_sign_fraction"]}', flush=True)
        print(f'BC_ERROR_REPORT={output}', flush=True)
        return report
    finally:
        (norm if norm is not None else base).close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        audit(args.run_dir, args.output)
    except (ValueError, FileNotFoundError, KeyError) as error:
        parser.error(str(error))
