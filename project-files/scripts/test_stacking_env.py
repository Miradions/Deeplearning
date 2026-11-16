"""Regression tests for StackingEnv: geometry, action interface, detector, reward, API.

No rendering is needed. Run from the repository root:

    python project-files/scripts/test_stacking_env.py

Each check prints one line and the script exits non-zero on the first failure, so the
output can be pasted into the README as evidence.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from gymnasium.utils.env_checker import check_env

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from environments.rewards import MAX_SCORE, RewardState, staged_reward  # noqa: E402
from environments.stacking_env import OBS_DIM, OBS_LAYOUT, StackConfig, StackingEnv  # noqa: E402


def assert_observation(env, obs):
    assert obs.shape == (OBS_DIM,), obs.shape
    assert env.observation_space.contains(obs), f'Observation outside its space: {obs}'
    assert np.isfinite(obs).all()


def hold_open(env):
    action = np.zeros(env.action_space.shape, dtype=np.float32)
    action[-1] = 1.0     # gripper open, no arm motion requested
    return action


def test_spaces_and_geometry():
    for mode, n_act in (('joint', 7), ('ee', 4)):
        env = StackingEnv(config=StackConfig(action_mode=mode))
        try:
            obs, info = env.reset(seed=42)
            assert env.action_space.shape == (n_act,)
            assert_observation(env, obs)
            model = env.physics.model
            assert model.name2id('red_box', 'geom') >= 0
            assert model.name2id('stack_target_geom', 'geom') >= 0
            cfg = env.config
            # Both cubes rest on the table: no gap under the target, no drop at reset.
            target_bottom = obs[OBS_LAYOUT['target_pos']][2] - cfg.cube_edge / 2
            assert abs(target_bottom - cfg.table_z) < 1e-6, target_bottom
            z0 = float(obs[OBS_LAYOUT['cube_pos']][2])
            for _ in range(25):
                obs, *_ = env.step(hold_open(env))
            z1 = float(obs[OBS_LAYOUT['cube_pos']][2])
            assert abs(z1 - z0) < 5e-4 and obs[OBS_LAYOUT['contacts']][3] == 1.0, (z0, z1)
            print(f'[ok] {mode:5s}: action {env.action_space.shape}, observation {obs.shape}, '
                  f'nq/nv/nu {model.nq}/{model.nv}/{model.nu}, cube rests at z={z1:.4f}, '
                  f'target bottom at z={target_bottom:.4f}')
        finally:
            env.close()


def test_joint_targets_accumulate():
    """The milestone-3 interface could never move a joint more than 0.15 rad."""
    env = StackingEnv(config=StackConfig(action_mode='joint'))
    try:
        obs, _ = env.reset(seed=42)
        start = obs[OBS_LAYOUT['arm_qpos']].copy()
        left_start = np.asarray(env.physics.data.qpos[:6]).copy()
        action = hold_open(env)
        action[0] = 1.0                       # waist only
        max_lead = 0.0
        for _ in range(40):
            obs, *_ = env.step(action)
            assert_observation(env, obs)
            max_lead = max(max_lead, float(np.abs(obs[OBS_LAYOUT['joint_lead']]).max()))
        moved = float(obs[OBS_LAYOUT['arm_qpos']][0] - start[0])
        left_moved = float(np.abs(np.asarray(env.physics.data.qpos[:6]) - left_start).max())
        assert moved > 0.5, f'waist moved only {moved:.3f} rad: targets do not accumulate'
        assert max_lead <= env.config.joint_max_lead + 1e-6, max_lead
        assert left_moved < 0.02, f'inactive arm moved {left_moved:.4f} rad'
        # Targets must stop at the joint limit instead of winding up past it.
        for _ in range(200):
            obs, *_ = env.step(action)
        assert env._target_q[0] <= env.kin.upper[0] + 1e-9
        print(f'[ok] joint mode: waist travelled {moved:.2f} rad in 40 steps (old limit 0.15), '
              f'lead <= {max_lead:.3f} rad, inactive arm moved {left_moved:.4f} rad, '
              f'target clipped at joint limit {env.kin.upper[0]:.3f}')
    finally:
        env.close()


def test_ee_mode_moves_straight_and_stays_top_down():
    env = StackingEnv(config=StackConfig(action_mode='ee'))
    try:
        obs, _ = env.reset(seed=42)
        start = obs[OBS_LAYOUT['pinch_pos']].copy()
        action = hold_open(env)
        action[2] = -1.0                      # straight down
        worst_tilt = 0.0
        for _ in range(60):
            obs, *_ = env.step(action)
            assert_observation(env, obs)
            approach = env.kin.gripper_rotation(env._data)[:, 0]
            worst_tilt = max(worst_tilt, float(np.degrees(np.arccos(-approach[2]))))
        end = obs[OBS_LAYOUT['pinch_pos']]
        floor = env.config.workspace_low[2]
        assert abs(end[2] - floor) < 0.006, f'pinch stopped at z={end[2]:.4f}, floor {floor}'
        assert np.abs(end[:2] - start[:2]).max() < 0.005, end - start
        assert worst_tilt < 3.0, worst_tilt
        # Sweep sideways: the finger closing axis must keep its world direction.
        action = hold_open(env)
        action[1] = 1.0
        closing_before = env.kin.gripper_rotation(env._data)[:, 1].copy()
        for _ in range(30):
            obs, *_ = env.step(action)
        closing_after = env.kin.gripper_rotation(env._data)[:, 1]
        swing = float(np.degrees(np.arccos(np.clip(closing_before @ closing_after, -1, 1))))
        assert swing < 3.0, swing
        print(f'[ok] ee mode: descended {start[2] - end[2]:.3f} m to the workspace floor, '
              f'xy drift {np.abs(end[:2] - start[:2]).max() * 1000:.1f} mm, gripper within '
              f'{worst_tilt:.2f} deg of vertical, closing axis swung {swing:.2f} deg over a '
              f'{obs[OBS_LAYOUT["pinch_pos"]][1] - end[1]:.2f} m sideways move')
    finally:
        env.close()


def run_passive_case(label, pose, expect_success):
    env = StackingEnv(config=StackConfig(action_mode='ee'))
    try:
        obs, info = env.reset(seed=42, options={'movable_pose': pose})
        assert_observation(env, obs)
        passed = False
        max_stable = 0
        for _ in range(200):
            obs, reward, terminated, truncated, info = env.step(hold_open(env))
            assert_observation(env, obs)
            max_stable = max(max_stable, info['consecutive_stable_steps'])
            if terminated or truncated:
                passed = bool(info['is_success'])
                break
        status = {k: (round(v, 4) if isinstance(v, float) else v)
                  for k, v in info['stack'].items()}
        assert passed == expect_success, f'{label}: unexpected classification {status}'
        print(f'[ok] detector, {label}: success={passed}, max_stable_steps={max_stable}, '
              f'status={status}')
        return info
    finally:
        env.close()


def test_success_detector():
    cfg = StackConfig()
    tx, ty, tz = cfg.target_xyz
    stacked_z = tz + cfg.cube_edge
    run_passive_case('aligned passive release', [tx, ty, stacked_z + 0.015, 1, 0, 0, 0], True)
    run_passive_case('off-target passive release', [0.20, 0.50, 0.07, 1, 0, 0, 0], False)
    # State the milestone-4 scripted run ended in (README section 19): cube tilted
    # 7.6 degrees, balanced on one corner of the target. Joint friction on the upstream
    # cube lets it stay there. It touches the target, is released, and is inside the xy
    # and z tolerances, so it used to count as stacked.
    info = run_passive_case(
        'tilted on a corner',
        [tx + 0.0003, ty + 0.0008, stacked_z + 0.0032, 0.9978, 0.0238, -0.0619, 0.0059], False)
    status = info['stack']
    old_criteria = (status['supported'] and status['released']
                    and status['xy_error'] <= cfg.xy_tolerance
                    and status['z_error'] <= cfg.z_tolerance)
    assert old_criteria and status['tilt_deg'] > cfg.max_tilt_deg, status
    print(f'      -> the pre-fix criteria accept this state; the tilt check '
          f'({status["tilt_deg"]:.1f} deg > {cfg.max_tilt_deg} deg) is what rejects it')


def test_reward_structure():
    kwargs = dict(cube_edge=0.04, lift_success_height=0.05, xy_tolerance=0.015,
                  release_aperture=0.65, reach_scale=5.0, align_scale=5.0,
                  hover_clearance=0.03, hover_radius=0.05, open_weight=0.2)

    def state(**overrides):
        base = dict(pinch_to_cube=0.2, opening=1.0, grasped=False, height=0.0, xy_error=0.12,
                    z_above_goal=-0.04, on_target=False, released=True, flat=True,
                    success=False)
        base.update(overrides)
        return RewardState(**base)

    def score(task, **overrides):
        return staged_reward(task, state(**overrides), **kwargs)[2]

    # Best case of each stage must score below the worst case of the next one.
    best_reach = score('stack', pinch_to_cube=0.0)
    worst_grasp = score('stack', pinch_to_cube=0.0, grasped=True, opening=0.6)
    best_grasp = score('stack', pinch_to_cube=0.0, grasped=True, height=0.036, opening=0.6)
    worst_carry = score('stack', pinch_to_cube=0.0, grasped=True, height=0.2, xy_error=0.5,
                        z_above_goal=0.16, opening=0.6)
    best_carry = score('stack', pinch_to_cube=0.0, grasped=True, height=0.045, xy_error=0.0,
                       z_above_goal=0.005, opening=0.6)
    worst_place = score('stack', on_target=True, xy_error=0.0, z_above_goal=0.0, opening=0.0,
                        released=False, flat=False, grasped=True, height=0.04)
    best_place = score('stack', on_target=True, xy_error=0.0, z_above_goal=0.0)
    done = score('stack', success=True)
    ladder = [best_reach, worst_grasp, best_grasp, worst_carry, best_carry, worst_place,
              best_place, done]
    assert all(a <= b for a, b in zip(ladder, ladder[1:])), ladder
    assert best_reach < worst_grasp and best_grasp <= worst_carry and best_carry < worst_place
    assert best_place < done == MAX_SCORE['stack']
    # A closed gripper away from the cube is worth less than an open one.
    assert score('stack', pinch_to_cube=0.05, opening=0.0) < score('stack', pinch_to_cube=0.05)
    assert score('lift', success=True) == MAX_SCORE['lift']
    print('[ok] reward ladder (stack):', ' <= '.join(f'{v:.2f}' for v in ladder))

    for mode in ('shaped', 'sparse'):
        env = StackingEnv(config=StackConfig(action_mode='ee', reward_mode=mode))
        try:
            env.reset(seed=0)
            rewards = [env.step(env.action_space.sample())[1] for _ in range(50)]
            low, high = (-1.0, 0.0) if mode == 'shaped' else (0.0, 0.0)
            assert low <= min(rewards) and max(rewards) <= high, (mode, min(rewards), max(rewards))
            print(f'[ok] reward_mode={mode}: 50 random steps gave rewards in '
                  f'[{min(rewards):.3f}, {max(rewards):.3f}]')
        finally:
            env.close()


def test_failure_termination():
    env = StackingEnv(config=StackConfig(action_mode='ee'))
    try:
        env.reset(seed=0, options={'movable_pose': [0.60, 0.50, 0.02, 1, 0, 0, 0]})
        _, reward, terminated, truncated, info = env.step(hold_open(env))
        assert terminated and not truncated and info.get('failure') == 'cube_out_of_reach'
        assert not info['is_success'] and reward == -env.config.failure_penalty, reward
        try:
            env.step(hold_open(env))
        except RuntimeError:
            pass
        else:
            raise AssertionError('step() after termination must require reset()')
        print(f'[ok] cube outside the reachable area ends the episode: reward {reward:.0f}, '
              f"failure='{info['failure']}'")
    finally:
        env.close()


def test_api_checkers():
    for mode in ('joint', 'ee'):
        for task in ('lift', 'stack'):
            env = StackingEnv(config=StackConfig(action_mode=mode, task=task))
            try:
                check_env(env, skip_render_check=True)
            finally:
                env.close()
    print('[ok] gymnasium check_env: joint/ee x lift/stack')
    try:
        from stable_baselines3.common.env_checker import check_env as sb3_check_env
    except ImportError:
        print('[skip] stable-baselines3 is not installed in this interpreter')
        return
    for mode in ('joint', 'ee'):
        env = StackingEnv(config=StackConfig(action_mode=mode))
        try:
            sb3_check_env(env, warn=True)
        finally:
            env.close()
    print('[ok] stable-baselines3 check_env: joint and ee')


def main():
    test_spaces_and_geometry()
    test_joint_targets_accumulate()
    test_ee_mode_moves_straight_and_stays_top_down()
    test_success_detector()
    test_reward_structure()
    test_failure_termination()
    test_api_checkers()
    print('PASS: geometry + accumulating action interface + detector + reward + Gymnasium API')
    print('NOTE: nothing here is learned behaviour. Robot-driven stacking is covered by '
          'test_scripted_grasp_place.py.')


if __name__ == '__main__':
    main()
