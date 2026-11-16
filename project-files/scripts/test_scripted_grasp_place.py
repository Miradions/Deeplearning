"""Scripted grasp-lift-place through the environment's own step() interface.

What a PASS means here
----------------------
The hand-written expert (environments/scripted_policy.py) sends the same kind of
actions a learned policy sends, and the episode ends because *StackingEnv's success
detector* fired. There is exactly one way to pass. For every episode the script also
reports how the cube reached the target:

* ``placed``  - cube-on-target contact appeared while the gripper was still closed;
* ``dropped`` - the gripper opened without that contact (a drop, not a place).

The earlier version of this test drove the actuators directly and could report PASS
after releasing the cube above the target. It is kept unchanged in
scripts/legacy/scripted_grasp_place_direct_ik.py for reference.

Usage (repository root):

    python project-files/scripts/test_scripted_grasp_place.py
    python project-files/scripts/test_scripted_grasp_place.py --episodes 40 \
        --jitter-x 0.05 --jitter-y 0.10 --yaw 0.785
    python project-files/scripts/test_scripted_grasp_place.py --task lift
    python project-files/scripts/test_scripted_grasp_place.py --joint-replay
    python project-files/scripts/test_scripted_grasp_place.py --viewer      # needs a display
    python project-files/scripts/test_scripted_grasp_place.py --video stack.mp4
    python project-files/scripts/test_scripted_grasp_place.py --inspect
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_FILES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_FILES))
from environments.rewards import REWARD_TERMS  # noqa: E402
from environments.scripted_policy import ScriptedStackPolicy  # noqa: E402
from environments.stacking_env import DT, OBS_LAYOUT, StackConfig, StackingEnv  # noqa: E402


def inspect(env):
    model = env.physics.model
    for kind, count in (('geom', model.ngeom), ('joint', model.njnt), ('body', model.nbody)):
        names = [model.id2name(i, kind) for i in range(count)]
        print(f'{kind}s ({count}):', [n for n in names if n])
    print('table top z:', env.config.table_z, ' cube edge:', env.config.cube_edge)
    print('target centre:', env.config.target_xyz, ' movable spawn:', env.config.movable_xyz)
    print('ready joint pose (waist, shoulder, elbow, forearm_roll, wrist_angle, wrist_rotate):',
          np.round(env._task.initial_arm_qpos[env._raw_offset:env._raw_offset + 6], 4))


def run_episode(env, policy, seed, *, viewer=None, frames=None, trace=None, verbose=True,
                replay_env=None):
    cfg = env.config
    obs, _ = env.reset(seed=seed)
    policy.reset()
    start_cube = obs[OBS_LAYOUT['cube_pos']].copy()
    replay_info = None
    if replay_env is not None:
        replay_env.reset(seed=seed)
    stages, info = [], {}
    shown = 0
    for t in range(cfg.max_steps):
        started = time.perf_counter()
        previous_targets = env._target_q.copy()
        action = policy.act(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        stages.append(info['stage'])
        if replay_env is not None and replay_info is None:
            # The same joint-target sequence, expressed as 7-D joint-mode actions.
            deltas = (env._target_q - previous_targets) / replay_env.config.joint_delta_limit
            joint_action = np.concatenate([np.clip(deltas, -1, 1), [action[-1]]])
            *_, r_term, r_trunc, r_info = replay_env.step(joint_action.astype(np.float32))
            if r_term or r_trunc:
                replay_info = r_info
        if trace is not None:
            trace.append([seed, t, policy.phase, info['stage'], reward,
                          *[info['reward_terms'][k] for k in REWARD_TERMS],
                          *obs[OBS_LAYOUT['pinch_pos']], *obs[OBS_LAYOUT['cube_pos']],
                          float(obs[OBS_LAYOUT['gripper_opening']][0])])
        if frames is not None:
            frames.append(env.render())
        if viewer is not None:
            if not viewer.is_running():
                raise KeyboardInterrupt
            viewer.sync()
            time.sleep(max(0.0, DT - (time.perf_counter() - started)))
        if verbose:
            while shown < len(policy.history):
                phase, began = policy.history[shown]
                terms = ' '.join(f'{k}={info["reward_terms"][k]:.2f}' for k in REWARD_TERMS)
                print(f'  step {began:3d}  -> {phase:8s} stage={info["stage"]} '
                      f'reward={reward:+.3f}  [{terms}]')
                shown += 1
        if terminated or truncated:
            break
    if replay_env is not None and replay_info is None:
        replay_info = {'is_success': False}

    status = info['stack']
    result = {
        'seed': seed, 'success': bool(info['is_success']), 'steps': t + 1,
        'placement': policy.placement, 'phase': policy.phase, 'max_stage': info['ep_max_stage'],
        'monotone_stage': bool(all(a <= b for a, b in zip(stages, stages[1:]))),
        'start': start_cube, 'status': status, 'failure': info.get('failure'),
        'replay_success': None if replay_info is None else bool(replay_info['is_success']),
    }
    if verbose:
        print(f'  start cube {np.round(start_cube, 3)} | finished in {t + 1} steps '
              f'({(t + 1) * DT:.2f} s of {cfg.max_steps * DT:.0f} s) | last phase {policy.phase}')
        print(f'  detector: xy_error={status["xy_error"] * 1000:.1f} mm, '
              f'z_error={status["z_error"] * 1000:.1f} mm, tilt={status["tilt_deg"]:.2f} deg, '
              f'supported={status["supported"]}, released={status["released"]}')
        if cfg.task == 'stack':
            print(f'  BRANCH: {policy.placement}  (placed = support contact while the gripper '
                  f'was still closed; dropped = released without it)')
        print(f'  reward stage never decreased: {result["monotone_stage"]}; '
              f'highest stage {info["ep_max_stage"]} of {env.success_stage}')
        if replay_info is not None:
            print(f'  joint-mode replay of the same joint targets: '
                  f'success={result["replay_success"]}')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--task', choices=('stack', 'lift'), default='stack')
    parser.add_argument('--episodes', type=int, default=1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--jitter-x', type=float, default=0.0, help='spawn half-range in x [m]')
    parser.add_argument('--jitter-y', type=float, default=0.0, help='spawn half-range in y [m]')
    parser.add_argument('--yaw', type=float, default=0.0, help='spawn yaw half-range [rad]')
    parser.add_argument('--joint-replay', action='store_true',
                        help='also replay the joint targets through action_mode="joint"')
    parser.add_argument('--viewer', action='store_true',
                        help='show the simulation in a real-time window')
    parser.add_argument('--video', type=Path, help='write an mp4 of the first episode')
    parser.add_argument('--trace', type=Path, help='write per-step reward terms to this CSV')
    parser.add_argument('--inspect', action='store_true',
                        help='print model names and the reset pose only; do not actuate')
    args = parser.parse_args()

    cfg = StackConfig(action_mode='ee', task=args.task,
                      spawn_xy_jitter=(args.jitter_x, args.jitter_y), spawn_yaw_jitter=args.yaw)
    env = StackingEnv(config=cfg, render_mode='rgb_array' if args.video else None)
    replay_env = None
    viewer = None
    try:
        if args.inspect:
            env.reset(seed=args.seed)
            inspect(env)
            return 0
        if args.joint_replay:
            replay_env = StackingEnv(config=StackConfig(
                action_mode='joint', task=args.task,
                spawn_xy_jitter=(args.jitter_x, args.jitter_y), spawn_yaw_jitter=args.yaw))
        if args.viewer:
            import mujoco.viewer
            viewer = mujoco.viewer.launch_passive(env.physics.model.ptr, env.physics.data.ptr)
            viewer.cam.lookat[:] = [0.14, 0.5, 0.08]
            viewer.cam.distance = 1.0
            viewer.cam.azimuth = 90
            viewer.cam.elevation = -25

        policy = ScriptedStackPolicy(cfg)
        frames = [] if args.video else None
        trace = [] if args.trace else None
        results = []
        for episode in range(args.episodes):
            verbose = args.episodes <= 3
            if verbose:
                print(f'Episode {episode} (seed {args.seed + episode}), task={args.task}')
            results.append(run_episode(
                env, policy, args.seed + episode, viewer=viewer,
                frames=frames if episode == 0 else None, trace=trace, verbose=verbose,
                replay_env=replay_env))

        if args.video:
            import imageio.v2 as imageio
            args.video.parent.mkdir(parents=True, exist_ok=True)
            imageio.mimsave(args.video, frames, fps=int(round(1 / DT)))
            print(f'wrote {len(frames)} frames to {args.video}')
        if args.trace:
            args.trace.parent.mkdir(parents=True, exist_ok=True)
            with open(args.trace, 'w', newline='') as handle:
                writer = csv.writer(handle)
                writer.writerow(['seed', 'step', 'phase', 'stage', 'reward', *REWARD_TERMS,
                                 'pinch_x', 'pinch_y', 'pinch_z', 'cube_x', 'cube_y', 'cube_z',
                                 'gripper_opening'])
                writer.writerows(trace)
            print(f'wrote {len(trace)} rows to {args.trace}')

        wins = [r for r in results if r['success']]
        print(f'SUMMARY task={args.task}: {len(wins)}/{len(results)} episodes succeeded '
              f'(spawn jitter x+-{args.jitter_x} m, y+-{args.jitter_y} m, yaw+-{args.yaw} rad)')
        if wins:
            steps = [r['steps'] for r in wins]
            print(f'  steps to success: mean {np.mean(steps):.0f}, max {max(steps)} '
                  f'of {cfg.max_steps}')
        if args.task == 'stack':
            branches = {b: sum(r['placement'] == b for r in wins) for b in ('placed', 'dropped')}
            print(f'  branch counts among successes: {branches}')
        if replay_env is not None:
            print(f'  joint-mode replay succeeded in '
                  f'{sum(bool(r["replay_success"]) for r in results)}/{len(results)} episodes')
        for r in results:
            if not r['success']:
                print(f'  FAILED seed {r["seed"]}: start {np.round(r["start"], 3)}, stopped in '
                      f'phase {r["phase"]}, max stage {r["max_stage"]}, failure {r["failure"]}')

        all_placed = args.task != 'stack' or all(r['placement'] == 'placed' for r in wins)
        if len(wins) == len(results) and all_placed:
            print('PASS: scripted expert reached the environment success condition in every '
                  'episode' + (', always by placing' if args.task == 'stack' else ''))
            return 0
        print('FAIL: see the episodes listed above')
        return 1
    except KeyboardInterrupt:
        return 130
    finally:
        if viewer is not None:
            while viewer.is_running():
                viewer.sync()
                time.sleep(0.02)
            viewer.close()
        env.close()
        if replay_env is not None:
            replay_env.close()


if __name__ == '__main__':
    sys.exit(main())
