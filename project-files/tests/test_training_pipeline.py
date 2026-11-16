"""Real, short PPO integration checks; no GPU, display, cluster or pytest required."""
from __future__ import annotations

import contextlib
import copy
import io
import json
import pickle
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

PROJECT_FILES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_FILES))

from agents.callbacks import HeldOutEvalCallback  # noqa: E402
from agents.common import (  # noqa: E402
    DEFAULT_EVAL_SET, load_config, load_eval_set, make_env_fn, make_stack_config, summarise,
)
from agents.evaluate import evaluate_run  # noqa: E402
from agents.watch_policy import watch  # noqa: E402
from agents.train_ppo import run_training, validate_config  # noqa: E402


def smoke_config():
    return load_config(PROJECT_FILES / 'configs' / 'smoke.yaml', [
        'train.vec_env=dummy', 'train.n_envs=1', 'train.total_timesteps=64',
        'train.checkpoint_freq=32', 'ppo.n_steps=32', 'ppo.n_epochs=1',
        'env.max_steps=20', 'eval.episodes=2', 'eval.freq=32',
    ])


class TrainingPipelineTests(unittest.TestCase):
    def test_configs_and_ablation_budgets(self):
        for path in (PROJECT_FILES / 'configs').glob('*.yaml'):
            validate_config(load_config(path))
        for task in ('lift', 'stack'):
            shaped = load_config(PROJECT_FILES / 'configs' / f'{task}_shaped.yaml')
            sparse = load_config(PROJECT_FILES / 'configs' / f'{task}_sparse.yaml')
            shaped['name'] = sparse['name']
            shaped['env']['reward_mode'] = 'sparse'
            self.assertEqual(shaped, sparse)
        for override in ('train.typo=1', 'env.typo=1', 'train.n_envs=0',
                         'ppo.batch_size=7', 'normalize.norm_obs=maybe', 'eval.episodes=0'):
            with self.subTest(override=override), self.assertRaises(ValueError):
                cfg = load_config(PROJECT_FILES / 'configs/smoke.yaml', [override])
                validate_config(cfg)

    def test_fixed_eval_set(self):
        data = load_eval_set()
        poses = data['poses']
        self.assertEqual(poses.shape, (20, 7))
        self.assertEqual(len(np.unique(poses, axis=0)), 20)
        self.assertEqual(data['generator']['seed'], 20261116)
        np.testing.assert_allclose(np.linalg.norm(poses[:, 3:], axis=1), 1, atol=1e-5)
        rng = np.random.default_rng(data['generator']['seed'])
        for pose in poses:
            x, y, yaw = 0.20 + rng.uniform(-0.05, 0.05), 0.50 + rng.uniform(-0.10, 0.10), rng.uniform(-0.785, 0.785)
            np.testing.assert_allclose(pose, [round(x, 5), round(y, 5), 0.02,
                                            round(np.cos(yaw / 2), 6), 0, 0,
                                            round(np.sin(yaw / 2), 6)], atol=1e-10)
        self.assertEqual(summarise([{'success': False, 'return': 0, 'steps': 1,
                                    'max_stage': 0, 'failure': None,
                                    **{f'mean_{k}': 0 for k in ('reach', 'grasp', 'lift', 'align', 'stable')}}], 4)
                         ['mean_steps_to_success'], None)

    def test_updates_checkpoint_resume_transfer_and_frozen_eval(self):
        runs = PROJECT_FILES.parent / 'runs'
        runs.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='pipeline-test-', dir=runs) as folder:
            root = Path(folder)
            config = smoke_config()
            with contextlib.redirect_stdout(io.StringIO()):
                fresh = run_training(config, seed=0, run_dir=root / 'fresh')
            summary = json.loads((fresh / 'summary.json').read_text())
            self.assertEqual((summary['status'], summary['timesteps']), ('complete', 64))
            model = PPO.load(fresh / 'final_model.zip', device='cpu')
            self.assertGreater(model._n_updates, 0)
            for name in ('progress.csv', 'eval_log.csv', 'best_model.zip', 'best_vecnormalize.pkl',
                         'checkpoints/ppo_32_steps.zip', 'checkpoints/ppo_vecnormalize_32_steps.pkl'):
                self.assertTrue((fresh / name).is_file(), name)
            self.assertTrue(list(fresh.glob('events.out.tfevents.*')))
            self.assertEqual((fresh / 'eval_set.json').read_bytes(), DEFAULT_EVAL_SET.read_bytes())
            # Held-out rollouts must not contaminate training's observation statistics.
            with open(fresh / 'vecnormalize.pkl', 'rb') as handle:
                normalizer = pickle.load(handle)
            self.assertAlmostEqual(normalizer.obs_rms.count, 65.0001)
            cfg = make_stack_config(config['env'])
            vec = VecNormalize.load(str(fresh / 'vecnormalize.pkl'), DummyVecEnv([make_env_fn(cfg)]))
            evaluator = HeldOutEvalCallback(cfg, load_eval_set()['poses'][:2], 32, root / 'eval')
            evaluator.run_dir.mkdir()
            model.set_logger(configure(str(evaluator.run_dir), []))
            try:
                model.set_env(vec)
                evaluator.init_callback(model)
                before = copy.deepcopy(vec.obs_rms)
                evaluator.evaluate()
                np.testing.assert_array_equal(vec.obs_rms.mean, before.mean)
                np.testing.assert_array_equal(vec.obs_rms.var, before.var)
                self.assertEqual(vec.obs_rms.count, before.count)
            finally:
                evaluator.close()
                vec.close()
            with contextlib.redirect_stdout(io.StringIO()):
                result = evaluate_run(fresh, episodes=2, output=root / 'evaluation.json')
            self.assertEqual(result['summary']['episodes'], 2)
            self.assertEqual(json.loads((root / 'evaluation.json').read_text())['summary'], result['summary'])
            with contextlib.redirect_stdout(io.StringIO()):
                playback = watch(fresh, episodes=1, viewer=False, hold=False)
            self.assertEqual(playback[0]['success'], result['episodes'][0]['success'])
            self.assertEqual(playback[0]['steps'], result['episodes'][0]['steps'])
            self.assertAlmostEqual(playback[0]['return'], result['episodes'][0]['return'])
            with contextlib.redirect_stdout(io.StringIO()):
                resumed = run_training(config, seed=0, run_dir=root / 'resumed',
                                       resume=fresh, checkpoint_steps=32)
            resumed_summary = json.loads((resumed / 'summary.json').read_text())
            self.assertEqual((resumed_summary['initial_timesteps'], resumed_summary['timesteps']), (32, 96))
            stack_config = copy.deepcopy(config)
            stack_config['env']['task'] = 'stack'
            with contextlib.redirect_stdout(io.StringIO()):
                transferred = run_training(stack_config, seed=0, run_dir=root / 'stack', init_from=fresh)
            metadata = json.loads((transferred / 'metadata.json').read_text())
            self.assertEqual(metadata['mode'], 'transfer')
            self.assertTrue(metadata['source_model'].endswith('best_model.zip'))
            self.assertEqual(json.loads((transferred / 'summary.json').read_text())['initial_timesteps'], 0)
            with self.assertRaisesRegex(ValueError, 'identical env/PPO'):
                run_training(stack_config, seed=0, run_dir=root / 'bad-resume', resume=fresh)
            self.assertFalse((root / 'bad-resume').exists())
            with self.assertRaisesRegex(ValueError, 'original seed'):
                run_training(config, seed=1, run_dir=root / 'bad-seed', resume=fresh)
            self.assertFalse((root / 'bad-seed').exists())
            with self.assertRaises(FileExistsError):
                run_training(config, seed=0, run_dir=fresh)


if __name__ == '__main__':
    unittest.main(verbosity=2)
