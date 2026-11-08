"""Milestone 3 integration tests. Run in the VSC compute allocation."""
from pathlib import Path
import sys

import numpy as np
from gymnasium.utils.env_checker import check_env

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from environments.stacking_env import StackingEnv


def assert_observation(env, obs):
    assert env.observation_space.contains(obs), (
        f'Invalid observation shape={obs.shape}, values={obs}'
    )
    assert np.isfinite(obs).all()


def run_case(label, pose, expect_success):
    env = StackingEnv()
    try:
        obs, info = env.reset(seed=42, options={'movable_pose': pose})
        assert_observation(env, obs)
        action = np.zeros(7, dtype=np.float32)
        action[6] = 1.0  # command right gripper open; no arm movement requested
        passed = False
        max_stable = 0
        for t in range(200):
            obs, reward, terminated, truncated, info = env.step(action)
            assert_observation(env, obs)
            max_stable = max(max_stable, info['consecutive_stable_steps'])
            if terminated:
                passed = True
                break
            if truncated:
                break
        print(f'{label}: success={passed}, max_stable_steps={max_stable}, '
              f'last_status={info["stack"]}')
        assert passed == expect_success, f'{label}: unexpected stack classification'
    finally:
        env.close()


def main():
    env = StackingEnv()
    try:
        print('Gymnasium observation space:', env.observation_space)
        print('Gymnasium action space:', env.action_space)
        print('MuJoCo model nq/nv/nu:', env.physics.model.nq,
              env.physics.model.nv, env.physics.model.nu)
        obs, info = env.reset(seed=42)
        assert_observation(env, obs)
        assert obs.shape == (42,)
        assert env.physics.model.name2id('red_box', 'geom') >= 0
        assert env.physics.model.name2id('stack_target_geom', 'geom') >= 0
        # One-arm actuation: a small target offset should cause a measurable change.
        before = obs.copy()
        action = np.array([0.4, 0, 0, 0, 0, 0, 1], dtype=np.float32)
        for _ in range(15):
            obs, *_ = env.step(action)
        assert_observation(env, obs)
        right_motion = np.max(np.abs(obs[7:13] - before[7:13]))
        left_motion = np.max(np.abs(obs[:6] - before[:6]))
        print(f'Right arm max displacement: {right_motion:.5f} rad')
        print(f'Left arm max displacement: {left_motion:.5f} rad')
        assert right_motion > 1e-4, 'Active arm failed to respond'
        assert left_motion < 0.2, 'Inactive arm moved unexpectedly far'
    finally:
        env.close()

    target = np.array([0.08, 0.50, 0.05])
    positive_pose = [target[0], target[1], target[2] + 0.055, 1, 0, 0, 0]
    negative_pose = [0.20, 0.50, 0.10, 1, 0, 0, 0]
    run_case('aligned passive release', positive_pose, True)
    run_case('off-target passive release', negative_pose, False)

    # Checks Gymnasium's API and returned observation types, shapes and bounds.
    # May be relatively expensive because it resets and steps the physics model.
    print('Running Gymnasium check_env...')
    checked = StackingEnv()
    try:
        check_env(checked, skip_render_check=True)
    finally:
        checked.close()
    print('PASS: robot + two blocks + contact/release/stability + Gymnasium API')
    print('NOTE: this is scripted physics validation, NOT learned robot stacking.')


if __name__ == '__main__':
    main()
