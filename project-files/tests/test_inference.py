from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.save_util import load_from_zip_file
from stable_baselines3.common.vec_env import DummyVecEnv

PROJECT_FILES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_FILES))

from agents.inference import load_sb3_policy_for_inference
from agents.train_ppo_from_bc import BCRegularizedPPO


class InferenceFixtureEnv(gym.Env):
    observation_space = spaces.Box(-np.inf, np.inf, shape=(51,), dtype=np.float32)
    action_space = spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(51, dtype=np.float32), {}

    def step(self, action):
        return np.zeros(51, dtype=np.float32), 0.0, False, False, {}


class InferenceCheckpointTests(unittest.TestCase):
    def _save_checkpoint(self, path: Path, *, multiple_groups: bool):
        torch.manual_seed(731)
        model_class = BCRegularizedPPO if multiple_groups else PPO
        model = model_class(
            'MlpPolicy',
            DummyVecEnv([InferenceFixtureEnv]),
            n_steps=2,
            batch_size=2,
            n_epochs=1,
            policy_kwargs={'net_arch': [64, 64]},
            seed=731,
            device='cpu',
            verbose=0,
        )
        if multiple_groups:
            model.setup_bc(
                np.zeros((2, 51), dtype=np.float32),
                np.zeros((2, 4), dtype=np.float32),
                bc_coef=1.0,
                bc_decay=0.99,
                bc_batch_size=2,
                critic_warmup_rollouts=0,
                seed=731,
                actor_lr_ramp_rollouts=1,
            )
        model.save(path)
        return model, Path(f'{path}.zip')

    def test_real_sb3_checkpoints_ignore_optimizer_groups_and_preserve_actions(self):
        observations = np.linspace(-1.0, 1.0, 3 * 51, dtype=np.float32).reshape(3, 51)
        for label, multiple_groups, expected_groups in (
            ('bc', False, 1),
            ('ppo_from_bc', True, 2),
        ):
            with self.subTest(checkpoint=label), tempfile.TemporaryDirectory() as temp_dir:
                model, checkpoint = self._save_checkpoint(
                    Path(temp_dir) / label, multiple_groups=multiple_groups)
                _, params, _ = load_from_zip_file(str(checkpoint), device='cpu')
                self.assertEqual(len(params['policy.optimizer']['param_groups']), expected_groups)

                loaded = load_sb3_policy_for_inference(checkpoint, device='cpu')
                self.assertEqual(loaded.device.type, 'cpu')
                self.assertFalse(loaded.training)
                self.assertEqual(set(loaded.state_dict()), set(model.policy.state_dict()))
                for name, value in model.policy.state_dict().items():
                    self.assertTrue(torch.equal(loaded.state_dict()[name], value), name)

                expected_actions, _ = model.policy.predict(observations, deterministic=True)
                actual_actions, _ = loaded.predict(observations, deterministic=True)
                np.testing.assert_array_equal(actual_actions, expected_actions)

                tampered_params = dict(params)
                tampered_policy = dict(params['policy'])
                tampered_policy.pop(next(iter(tampered_policy)))
                tampered_params['policy'] = tampered_policy
                with mock.patch(
                    'stable_baselines3.common.save_util.load_from_zip_file',
                    return_value=(
                        load_from_zip_file(str(checkpoint), device='cpu')[0],
                        tampered_params,
                        None,
                    ),
                ):
                    with self.assertRaisesRegex(RuntimeError, 'Missing key'):
                        load_sb3_policy_for_inference(checkpoint, device='cpu')
                model.env.close()


if __name__ == '__main__':
    unittest.main()
