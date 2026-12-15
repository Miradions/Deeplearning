"""Three-cube scene, physical continuation and full-tower detector regressions."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agents.common import load_config, make_stack_config
from environments.three_cube_env import ThreeCubeEnv
from scripts.evaluate_three_cubes import CONFIG, POSES, load_contexts, run_episode


class ThreeCubeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = make_stack_config(load_config(CONFIG)['env'])
        cls.contexts = load_contexts(POSES)

    def setUp(self):
        self.env = ThreeCubeEnv(config=self.cfg)
        self.addCleanup(self.env.close)

    def test_reset_preserves_ready_arm_and_both_randomized_cube_poses(self):
        row = self.contexts[0]
        obs, _ = self.env.reset(options={'movable_pose': row['first_pose'],
                                         'third_pose': row['third_pose']})
        self.assertEqual(obs.shape, (51,))
        np.testing.assert_allclose(self.env.kin.pinch_position(self.env._data),
                                   self.cfg.ready_pinch_xyz, atol=1e-4)
        for refs, expected in ((self.env._red_refs, row['first_pose'][:7]),
                               (self.env._green_refs, row['third_pose'])):
            np.testing.assert_allclose(self.env._data.qpos[refs[3]:refs[3] + 7], expected)

    def test_pair_switch_changes_observation_roles_without_changing_physics(self):
        from environments.scripted_policy import ScriptedStackPolicy
        row = self.contexts[0]
        obs, _ = self.env.reset(options={'movable_pose': row['first_pose'],
                                         'third_pose': row['third_pose']})
        with self.assertRaises(RuntimeError):
            self.env.begin_second_placement()
        expert = ScriptedStackPolicy(self.cfg)
        for _ in range(self.cfg.max_steps):
            obs, _, done, truncated, info = self.env.step(expert.act(obs))
            if done or truncated:
                break
        self.assertTrue(info['is_success'])
        before = [np.array(x).copy() for x in (self.env._data.qpos, self.env._data.qvel,
                                               self.env._data.ctrl, self.env._pinch_target)]
        time = self.env._data.time
        obs = self.env.begin_second_placement()
        for a, b in zip(before, (self.env._data.qpos, self.env._data.qvel,
                                self.env._data.ctrl, self.env._pinch_target)):
            np.testing.assert_array_equal(a, b)
        self.assertEqual(self.env._data.time, time)
        np.testing.assert_allclose(obs[29:32], self.env._data.xpos[self.env._red_refs[1]])
        self.assertAlmostEqual(float(obs[31]), .06, delta=.009)

    def test_expert_completes_both_placements_and_tower_survives_withdrawal(self):
        row = run_episode(self.env, self.contexts[0])
        self.assertTrue(row['success'])
        self.assertEqual(len(row['placements']), 2)
        self.assertEqual(row['verification_stable_steps'], 50)
        self.assertTrue(row['final_tower']['middle']['stable_now'])
        self.assertTrue(row['final_tower']['top']['stable_now'])

    def test_displaced_middle_invalidates_tower_and_reset_restores_first_pair(self):
        self.assertTrue(run_episode(self.env, self.contexts[0])['success'])
        self.env._data.qpos[self.env._red_refs[3]] += .06
        self.env.physics.forward()
        self.assertFalse(self.env.tower_status()['stable_now'])
        self.assertFalse(self.env.stack_status()['stable_now'])
        self.env.reset()
        self.assertEqual(self.env.placement, 1)
        self.assertEqual(self.env._move_geom, self.env._red_refs[0])
        self.assertEqual(self.env._target_geom, self.env._base_refs[0])


if __name__ == '__main__':
    unittest.main()
