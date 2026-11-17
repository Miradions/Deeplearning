"""Read-only checkpoint audit: normalization, paired orientation masking and traces.

Outputs are diagnostics/validation, never an untouched final-test claim.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agents.common import (OBS_LAYOUT, evaluate_on_poses, load_config, load_eval_set,
                           make_env_fn, make_stack_config, sb3_actor, write_json)
from agents.train_ppo import repo_path, source_files
from environments.stacking_env import StackingEnv


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inspect(run_dir, *, best=False, rotation_set, output_dir=None, limit=None, trace_only=False,
            observation_shift=False):
    run = repo_path(run_dir)
    cfg = make_stack_config(load_config(run / 'config.yaml')['env'])
    if cfg.action_mode != 'ee':
        raise ValueError('This audit labels the four EE/gripper actions only')
    rotation_path = repo_path(rotation_set)
    saved_path = run / 'eval_set.json'
    rotated = np.array(load_eval_set(rotation_path)['poses'], copy=True)
    saved = np.array(load_eval_set(saved_path)['poses'], copy=True)
    if limit is not None:
        if limit <= 0:
            raise ValueError('limit must be positive')
        rotated, saved = rotated[:limit], saved[:limit]
    # Same XYZ and ordering: the control changes only the reset quaternion.
    unrotated = rotated.copy()
    unrotated[:, 3:] = (1, 0, 0, 0)
    model_path, stats_path = source_files(run, transfer=best, checkpoint_steps=None)
    stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out = repo_path(output_dir) if output_dir else run / f'policy-audit-{stamp}'
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    model = PPO.load(str(model_path), device='cpu')
    base = DummyVecEnv([make_env_fn(cfg)])
    norm = env = None
    try:
        norm = VecNormalize.load(str(stats_path), base)
        norm.training = False
        norm.norm_reward = False
        env = StackingEnv(config=cfg)
        mean, var = norm.obs_rms.mean.copy(), norm.obs_rms.var.copy()
        count = float(norm.obs_rms.count)
        sd = np.sqrt(var + norm.epsilon)
        indices = range(OBS_LAYOUT['cube_quat'].start, OBS_LAYOUT['cube_quat'].stop)
        quat_initial = {}
        for name, poses in [('rotated', rotated), ('unrotated', unrotated)]:
            values = []
            for pose in poses:
                obs, _ = env.reset(seed=0, options={'movable_pose': pose})
                values.append((obs - mean) / sd if norm.norm_obs else obs)
            values = np.asarray(values)[:, list(indices)]
            quat_initial[name] = {
                'max_abs_preclip_by_component': np.abs(values).max(axis=0),
                'fraction_beyond_clip_by_component':
                    (np.abs(values) > norm.clip_obs).mean(axis=0) if norm.norm_obs else [0]*4,
            }
        report = {
            'run': str(run), 'checkpoint': str(model_path), 'normalizer': str(stats_path),
            'checkpoint_sha256': digest(model_path), 'normalizer_sha256': digest(stats_path),
            'config_sha256': digest(run / 'config.yaml'),
            'rotation_set': str(rotation_path), 'rotation_set_sha256': digest(rotation_path),
            'trace_set': str(saved_path), 'trace_set_sha256': digest(saved_path),
            'saved_model_timesteps': model.num_timesteps, 'norm_obs': norm.norm_obs,
            'normalization_count': count, 'clip_obs': norm.clip_obs,
            'observation_mean': mean, 'observation_std': sd,
            'action_std_xyz_gripper': model.policy.log_std.exp().detach().cpu().numpy(),
            'initial_quaternion_inputs': quat_initial,
            'mask_warning': 'Identity quaternion is substituted at every step, including carry. '
                            'This is an input ablation, not a physical orientation correction.',
            'paired_evaluations': {},
        }
        actor = sb3_actor(model, norm)

        def masked(obs):
            obs = obs.copy()
            obs[OBS_LAYOUT['cube_quat']] = (1, 0, 0, 0)
            return actor(obs)

        for name, poses in ([] if trace_only else [('rotated', rotated), ('unrotated', unrotated)]):
            for masking, act in [('normal', actor), ('masked', masked)]:
                label = f'{name}_{masking}'
                summary, episodes = evaluate_on_poses(env, act, poses)
                report['paired_evaluations'][label] = {'summary': summary, 'episodes': episodes}
                print(label, 'success=', summary['success_rate'],
                      'grasp=', summary['grasp_rate'], flush=True)
        for name in (() if trace_only else ('rotated', 'unrotated')):
            a = report['paired_evaluations'][f'{name}_normal']['episodes']
            b = report['paired_evaluations'][f'{name}_masked']['episodes']
            report[f'{name}_paired_success_changes'] = {
                'normal_fail_masked_success': sum(not x['success'] and y['success'] for x,y in zip(a,b)),
                'normal_success_masked_fail': sum(x['success'] and not y['success'] for x,y in zip(a,b)),
            }
        episodes = []
        precision_rows = []
        input_steps = 0
        input_clip_counts = np.zeros_like(mean, dtype=np.int64)
        input_max_abs = np.zeros_like(mean)
        with (out / 'traces.csv').open('x', newline='') as f:
            writer = None
            for episode, pose in enumerate(saved):
                obs, _ = env.reset(seed=0, options={'movable_pose': pose})
                total, max_stage = 0., 0
                previous_command_opening = 1.0
                previous_stage = 0
                first_close = first_measured_close = None
                events = {'ever_grasped': False, 'ever_lifted': False,
                          'ever_supported_aligned': False, 'ever_open_touching_on_target': False,
                          'ever_tilted_on_target': False, 'lost_grasp_after_lift': False}
                for step in range(cfg.max_steps):
                    if observation_shift:
                        preclip = (obs - mean) / sd if norm.norm_obs else obs
                        magnitudes = np.abs(preclip)
                        input_steps += 1
                        input_clip_counts += (magnitudes > norm.clip_obs) if norm.norm_obs else False
                        input_max_abs = np.maximum(input_max_abs, magnitudes)
                    action = np.asarray(actor(obs))
                    delta = obs[OBS_LAYOUT['pinch_to_cube']].copy()
                    pre_opening = env._gripper_opening()
                    closing_axis = env.kin.gripper_rotation(env._data)[:, 1]
                    with torch.no_grad():
                        tensor, _ = model.policy.obs_to_tensor(norm.normalize_obs(obs.copy()))
                        raw_mean = model.policy.get_distribution(tensor).distribution.mean.cpu().numpy()[0]
                    command_opening = .5 * (float(action[3]) + 1.)
                    close_crossing = previous_command_opening >= cfg.release_aperture and command_opening < cfg.release_aperture
                    pre = dict(pre_stage=previous_stage, pre_opening=pre_opening,
                               command_opening=command_opening,
                               command_close_crossing=bool(close_crossing),
                               pre_closing_axis_error=float(delta @ closing_axis),
                               **{f'pre_cube_minus_pinch_{k}': float(v) for k,v in zip('xyz',delta)},
                               **{f'raw_mean_{k}': float(v) for k,v in zip(('x','y','z','grip'),raw_mean)})
                    if close_crossing and first_close is None:
                        first_close = dict(step=step+1, **pre)
                    obs, reward, terminated, truncated, info = env.step(action)
                    c = env._scan_contacts()
                    s = info['stack']
                    opening = env._gripper_opening()
                    measured_crossing = pre_opening >= cfg.release_aperture and opening < cfg.release_aperture
                    if measured_crossing and first_measured_close is None:
                        first_measured_close = dict(step=step+1, **pre)
                    vel = np.asarray(env._data.qvel[env._free_dof_adr:env._free_dof_adr+6])
                    on_target = bool(s['supported'] and s['xy_error'] <= cfg.xy_tolerance)
                    events['lost_grasp_after_lift'] |= bool(events['ever_lifted'] and
                        not info['grasped'] and not c['target'])
                    events['ever_grasped'] |= bool(info['grasped'])
                    events['ever_lifted'] |= bool(info['grasped'] and info['cube_height'] >= cfg.cube_edge-.003)
                    events['ever_supported_aligned'] |= on_target
                    events['ever_open_touching_on_target'] |= bool(on_target and opening >= cfg.release_aperture and c['robot'])
                    events['ever_tilted_on_target'] |= bool(on_target and s['tilt_deg'] > cfg.max_tilt_deg)
                    row = dict(episode=episode, step=step+1, stage=info['stage'],
                               grasped=info['grasped'], opening=opening,
                               cube_height=info['cube_height'],
                               linear_speed=float(np.linalg.norm(vel[:3])),
                               angular_speed=float(np.linalg.norm(vel[3:])),
                               stable_steps=info['consecutive_stable_steps'],
                               success=info['is_success'], measured_close_crossing=bool(measured_crossing), **pre, **s,
                               **{f'contact_{k}': v for k,v in c.items()},
                               **{f'action_{k}': float(v) for k,v in zip(('x','y','z','grip'),action)})
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    precision_rows.append(row)
                    previous_command_opening = command_opening
                    previous_stage = info['stage']
                    total += reward
                    max_stage = max(max_stage, info['stage'])
                    if terminated or truncated:
                        break
                episodes.append(dict(episode=episode, pose=pose, success=info['is_success'],
                                     steps=step+1, max_stage=max_stage, total_return=total,
                                     failure=info.get('failure'), events=events, final=row,
                                     first_command_close=first_close,
                                     first_measured_close=first_measured_close))
        precision = {'warning': 'Saturation is descriptive. Closing errors are pre-step offsets; '
                     'threshold crossings do not establish pad contact or a valid grasp.',
                     'saturation_by_pre_stage': {}, 'first_closing_offsets': {}}
        for stage in range(5):
            selected = [r for r in precision_rows if r['pre_stage'] == stage]
            if selected:
                actions = np.array([[r[f'action_{k}'] for k in 'xyz'] for r in selected])
                precision['saturation_by_pre_stage'][str(stage)] = {
                    'steps': len(selected), 'fraction_abs_action_ge_0_999_xyz': (abs(actions)>=.999).mean(axis=0)}
        for event in ('first_command_close','first_measured_close'):
            precision['first_closing_offsets'][event] = {}
            for label, success in [('success',True),('failure',False)]:
                chosen = [e[event] for e in episodes if e['success']==success and e[event] is not None]
                precision['first_closing_offsets'][event][label] = {
                    'episodes_with_event': len(chosen),
                    'median_abs_world_y_m': float(np.median([abs(r['pre_cube_minus_pinch_y']) for r in chosen])) if chosen else None,
                    'median_abs_closing_axis_m': float(np.median([abs(r['pre_closing_axis_error']) for r in chosen])) if chosen else None}
        report['precision_summary'] = precision
        report['trace_only'] = trace_only
        report['trace_episodes'] = episodes
        failed = [e for e in episodes if not e['success']]
        report['trace_summary'] = {
            'episodes': len(episodes), 'successes': len(episodes)-len(failed),
            'failed_episode_event_counts': {k: sum(e['events'][k] for e in failed) for k in events},
            'warning': 'Event flags overlap and describe observations, not proven failure causes.',
        }
        if observation_shift:
            clipped_fraction = input_clip_counts / max(input_steps, 1)
            report['rollout_observation_inputs'] = {
                'steps': input_steps, 'normalized': norm.norm_obs,
                'clip_threshold': norm.clip_obs,
                'max_abs_preclip_by_observation': input_max_abs,
                'fraction_clipped_by_observation': clipped_fraction,
                'observation_layout': {k: [v.start, v.stop] for k, v in OBS_LAYOUT.items()},
                'warning': 'Measured on student states before the existing normalization clip. '
                           'Clipping is descriptive, not proof of failure causation; statistics remain frozen.',
            }
            most_clipped = np.argsort(clipped_fraction)[-5:][::-1]
            print('OBSERVATION_SHIFT=', {
                'steps': input_steps,
                'features_with_any_clipping': int(np.count_nonzero(input_clip_counts)),
                'most_clipped_indices': most_clipped.tolist(),
                'fractions_at_those_indices': clipped_fraction[most_clipped].tolist(),
            }, flush=True)
        # Evaluation must never update the inherited observation statistics.
        if count != norm.obs_rms.count or not np.array_equal(mean, norm.obs_rms.mean) or not np.array_equal(var, norm.obs_rms.var):
            raise RuntimeError('Normalization changed during diagnostics')
        write_json(out / 'report.json', report)
        print('ACTION_STD=', report['action_std_xyz_gripper'], flush=True)
        print('NORM_COUNT=', count, flush=True)
        print('TRACE_SUMMARY=', report['trace_summary'], flush=True)
        print('PRECISION_SUMMARY=', precision, flush=True)
        print(f'AUDIT_DIR={out}', flush=True)
        return report
    finally:
        if env is not None:
            env.close()
        (norm if norm is not None else base).close()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run_dir', type=Path)
    p.add_argument('--best', action='store_true')
    p.add_argument('--rotation-set', type=Path, required=True)
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--limit', type=int, help='smoke-check only: limit pose count per condition')
    p.add_argument('--trace-only', action='store_true', help='skip repeated paired rotation simulations')
    p.add_argument('--observation-shift', action='store_true', help='summarize pre-clipping inputs on student trajectories')
    a = p.parse_args()
    inspect(a.run_dir, best=a.best, rotation_set=a.rotation_set,
            output_dir=a.output_dir, limit=a.limit, trace_only=a.trace_only,
            observation_shift=a.observation_shift)
