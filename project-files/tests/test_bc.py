"""Focused invariants for actor-only imitation and episode-wise data handling."""
import dataclasses
from pathlib import Path
import sys
import unittest

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agents.common import make_env_fn
from agents.train_bc import actor_parameters, mean_squared_error, raw_actor_mean, same_pose
from environments.stacking_env import StackConfig


class BCTests(unittest.TestCase):
    def test_pose_equivalence_includes_quaternion_sign(self):
        a = [.2, .5, .02, 1., 0, 0, 0]
        self.assertTrue(same_pose(a, [.2, .5, .02, -1., 0, 0, 0]))
        self.assertFalse(same_pose(a, [.21, .5, .02, 1., 0, 0, 0]))

    def test_actor_fit_preserves_variance_critic_and_statistics(self):
        torch.set_num_threads(1)
        cfg = StackConfig(action_mode='ee')
        vec = VecNormalize(DummyVecEnv([make_env_fn(cfg)]), norm_obs=True, norm_reward=False)
        try:
            rng = np.random.default_rng(7)
            train_obs = rng.normal(size=(80, 51)).astype(np.float32)
            validation_obs = np.full((20, 51), 10., dtype=np.float32)
            vec.obs_rms.update(train_obs)
            vec.training = False
            stats = (vec.obs_rms.mean.copy(), vec.obs_rms.var.copy(), vec.obs_rms.count)
            model = PPO('MlpPolicy', vec, seed=7, device='cpu', n_steps=32,
                        batch_size=32, policy_kwargs={'net_arch': [64, 64]})
            params = actor_parameters(model.policy)
            frozen = {n: p.detach().clone() for n,p in model.policy.named_parameters() if not p.requires_grad}
            x = torch.from_numpy(vec.normalize_obs(train_obs).astype(np.float32))
            y = torch.tanh(x[:, :4] * .25)
            before = mean_squared_error(model.policy, x, y)
            opt = torch.optim.Adam(params, lr=.01)
            for _ in range(25):
                loss = (raw_actor_mean(model.policy, x) - y).square().mean()
                opt.zero_grad(); loss.backward(); opt.step()
            self.assertLess(mean_squared_error(model.policy, x, y), before * .15)
            for name,p in model.policy.named_parameters():
                if name in frozen:
                    self.assertTrue(torch.equal(p.detach(), frozen[name]), name)
            torch.testing.assert_close(model.policy.log_std.exp(), torch.ones(4))
            vec.normalize_obs(validation_obs)
            np.testing.assert_array_equal(vec.obs_rms.mean, stats[0])
            np.testing.assert_array_equal(vec.obs_rms.var, stats[1])
            self.assertEqual(vec.obs_rms.count, stats[2])
            self.assertAlmostEqual(vec.obs_rms.count, len(train_obs) + 1e-4)
            self.assertEqual(model.num_timesteps, 0)
        finally:
            vec.close()


if __name__ == '__main__': unittest.main()
