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


def inspect(run_dir, *, best=False, rotation_set, output_dir=None, limit=None):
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

        for name, poses in [('rotated', rotated), ('unrotated', unrotated)]:
            for masking, act in [('normal', actor), ('masked', masked)]:
                label = f'{name}_{masking}'
                summary, episodes = evaluate_on_poses(env, act, poses)
                report['paired_evaluations'][label] = {'summary': summary, 'episodes': episodes}
                print(label, 'success=', summary['success_rate'],
                      'grasp=', summary['grasp_rate'], flush=True)
        for name in ('rotated', 'unrotated'):
            a = report['paired_evaluations'][f'{name}_normal']['episodes']
            b = report['paired_evaluations'][f'{name}_masked']['episodes']
            report[f'{name}_paired_success_changes'] = {
                'normal_fail_masked_success': sum(not x['success'] and y['success'] for x,y in zip(a,b)),
                'normal_success_masked_fail': sum(x['success'] and not y['success'] for x,y in zip(a,b)),
            }
        episodes = []
        with (out / 'traces.csv').open('x', newline='') as f:
            writer = None
            for episode, pose in enumerate(saved):
                obs, _ = env.reset(seed=0, options={'movable_pose': pose})
                total, max_stage = 0., 0
                events = {'ever_grasped': False, 'ever_lifted': False,
                          'ever_supported_aligned': False, 'ever_open_touching_on_target': False,
                          'ever_tilted_on_target': False, 'lost_grasp_after_lift': False}
                for step in range(cfg.max_steps):
                    action = np.asarray(actor(obs))
                    obs, reward, terminated, truncated, info = env.step(action)
                    c = env._scan_contacts()
                    s = info['stack']
                    opening = env._gripper_opening()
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
                               success=info['is_success'], **s,
                               **{f'contact_{k}': v for k,v in c.items()},
                               **{f'action_{k}': float(v) for k,v in zip(('x','y','z','grip'),action)})
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    total += reward
                    max_stage = max(max_stage, info['stage'])
                    if terminated or truncated:
                        break
                episodes.append(dict(episode=episode, pose=pose, success=info['is_success'],
                                     steps=step+1, max_stage=max_stage, total_return=total,
                                     failure=info.get('failure'), events=events, final=row))
        report['trace_episodes'] = episodes
        failed = [e for e in episodes if not e['success']]
        report['trace_summary'] = {
            'episodes': len(episodes), 'successes': len(episodes)-len(failed),
            'failed_episode_event_counts': {k: sum(e['events'][k] for e in failed) for k in events},
            'warning': 'Event flags overlap and describe observations, not proven failure causes.',
        }
        # Evaluation must never update the inherited observation statistics.
        if count != norm.obs_rms.count or not np.array_equal(mean, norm.obs_rms.mean) or not np.array_equal(var, norm.obs_rms.var):
            raise RuntimeError('Normalization changed during diagnostics')
        write_json(out / 'report.json', report)
        print('ACTION_STD=', report['action_std_xyz_gripper'], flush=True)
        print('NORM_COUNT=', count, flush=True)
        print('TRACE_SUMMARY=', report['trace_summary'], flush=True)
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
    a = p.parse_args()
    inspect(a.run_dir, best=a.best, rotation_set=a.rotation_set,
            output_dir=a.output_dir, limit=a.limit)
