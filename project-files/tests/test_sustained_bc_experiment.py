"""Protocol and miniature end-to-end checks for sustained BC supervision."""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import yaml
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

PROJECT_FILES = Path(__file__).resolve().parents[1]
ROOT = PROJECT_FILES.parent
sys.path.insert(0, str(PROJECT_FILES))

from agents.common import evaluate_on_poses, load_config, make_env_fn, make_stack_config, sb3_actor, write_json
from agents.evaluate import evaluate_run
from agents.train_ppo_from_bc import run as train_from_bc
from scripts.analyze_sustained_bc_comparison import analyze
from scripts.validate_sustained_bc_eval_sets import EXPECTED, RANGES, validate


class _PolicyFixtureEnv(gym.Env):
    observation_space = spaces.Box(-np.inf, np.inf, shape=(51,), dtype=np.float32)
    action_space = spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(51, dtype=np.float32), {}

    def step(self, action):
        return np.zeros(51, dtype=np.float32), 0.0, False, False, {}


def _eval_set(name: str, seed: int, n: int, rng: np.random.Generator) -> dict:
    poses = []
    while len(poses) < n:
        x = 0.20 + rng.uniform(-0.05, 0.05)
        y = 0.50 + rng.uniform(-0.10, 0.10)
        tx = 0.08 + rng.uniform(-0.04, 0.04)
        ty = 0.50 + rng.uniform(-0.10, 0.10)
        if np.hypot(x - tx, y - ty) < 0.10:
            continue
        yaw = rng.uniform(-RANGES['yaw_half_range_rad'], RANGES['yaw_half_range_rad'])
        poses.append([round(x, 5), round(y, 5), 0.02, round(float(np.cos(yaw / 2)), 6),
                      0.0, 0.0, round(float(np.sin(yaw / 2)), 6), round(tx, 5), round(ty, 5)])
    return {
        'name': name,
        'generator': {'seed': seed, 'n': n, **RANGES},
        'nominal_pose': [0.20, 0.50, 0.02, 1.0, 0.0, 0.0, 0.0],
        'poses': poses,
    }


class SustainedBCExperimentTests(unittest.TestCase):
    def test_reserved_eval_set_validator_checks_disjoint_fresh_sets(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir)
            dev_name, dev_seed, dev_n = EXPECTED['development']
            test_name, test_seed, test_n = EXPECTED['test']
            dev = _eval_set(dev_name.removesuffix('.json'), dev_seed, dev_n,
                            np.random.default_rng(dev_seed))
            test = _eval_set(test_name.removesuffix('.json'), test_seed, test_n,
                             np.random.default_rng(test_seed))
            dev_path, test_path = folder / dev_name, folder / test_name
            dev_path.write_text(json.dumps(dev), encoding='utf-8')
            test_path.write_text(json.dumps(test), encoding='utf-8')
            self.assertEqual(validate(dev_path, test_path), {'development': dev_n, 'test': test_n})
            test['generator']['seed'] = dev_seed
            test_path.write_text(json.dumps(test), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'reserved seed'):
                validate(dev_path, test_path)

    def test_launchers_pin_the_single_factor_and_reuse_verified_environment(self):
        prep = (ROOT / 'prepare-sustained-bc-eval-sets.sh').read_text(encoding='utf-8')
        train = (ROOT / 'train-ppo-sustained-bc.slurm').read_text(encoding='utf-8')
        evaluate = (ROOT / 'evaluate-sustained-bc.slurm').read_text(encoding='utf-8')
        for contents in (prep, train, evaluate):
            self.assertIn('source project-files/scripts/diagnostic_environment.sh', contents)
            self.assertIn('filter_diagnostic_pythonpath', contents)
        self.assertIn('--bc-decay 1.0', train)
        self.assertIn('--bc-coef 1.0', train)
        for fixed in ('--total-timesteps 5120000', '--init-std 0.3',
                      '--critic-warmup-rollouts 100', '--actor-lr-ramp-rollouts 100',
                      '--bc-batch-size 256'):
            self.assertIn(fixed, train)
        self.assertIn('ppo-both-yaw-62909317_', train)
        self.assertIn('stack-bc-62909315_', train)
        self.assertEqual(evaluate.count('evaluate_final_test.py'), 2)

    def test_paired_analysis_applies_predeclared_thresholds(self):
        import hashlib

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            eval_set = root / 'locked.json'
            eval_set.write_text('{"poses": []}\n', encoding='utf-8')
            result_dir = root / 'results'
            result_dir.mkdir()
            eval_hash = hashlib.sha256(eval_set.read_bytes()).hexdigest()
            (result_dir / 'summary.json').write_text(json.dumps({
                'eval_set_sha256': eval_hash, 'checkpoint': 'final',
            }), encoding='utf-8')
            for seed in range(3):
                for arm in ('decay', 'sustained'):
                    successes = 100 if arm == 'decay' else (170 if seed < 2 else 120)
                    payload = {
                        'eval_set': str(eval_set.resolve()),
                        'episodes': [{'success': index < successes} for index in range(200)],
                    }
                    (result_dir / f'{arm}_s{seed}.json').write_text(
                        json.dumps(payload), encoding='utf-8')
            report = analyze(result_dir, eval_set)
            decision = report['predeclared_decision']
            self.assertEqual(decision['task_viability_seed_count_ge_80_percent'], 2)
            self.assertEqual(decision['treatment_supporting_seed_ids'], ['0', '1'])
            self.assertTrue(decision['treatment_supported'])

    def test_miniature_bc_regularized_training_and_final_evaluation(self):
        """Train a tiny BC-initialized PPO, then load/evaluate its final checkpoint."""
        with tempfile.TemporaryDirectory(prefix='sustained-bc-mini-') as temp_dir:
            root = Path(temp_dir)
            eval_path = root / 'eval-set.json'
            pose = [0.21, 0.51, 0.02, 1.0, 0.0, 0.0, 0.0, 0.08, 0.50]
            eval_data = {'name': 'mini', 'nominal_pose': [0.20, 0.50, 0.02, 1, 0, 0, 0],
                         'poses': [pose]}
            eval_path.write_text(json.dumps(eval_data), encoding='utf-8')
            config = load_config(PROJECT_FILES / 'configs' / 'bc_stack_both_yaw.yaml')
            config['env']['max_steps'] = 2
            config['train'].update(n_envs=1, vec_env='dummy', total_timesteps=8, device='cpu')
            config['ppo'].update(n_steps=2, batch_size=2, n_epochs=1)
            config['eval'].update(path=str(eval_path), episodes=1, freq=2)
            config_path_text = yaml.safe_dump(config, sort_keys=False)

            dataset = root / 'demonstrations'
            dataset.mkdir()
            observations = np.asarray([[0.0] * 51, [0.2] * 51, [0.5] * 51, [0.8] * 51], dtype=np.float32)
            actions = np.asarray([[0.1, 0, 0, -1], [0.2, 0, 0, -1],
                                  [0.1, 0.1, 0, 1], [0.2, 0.1, 0, 1]], dtype=np.float32)
            episode_ids = np.asarray([0, 0, 1, 1], dtype=np.int32)
            phases = np.asarray(['approach', 'grasp', 'approach', 'release'], dtype='U16')
            np.savez_compressed(dataset / 'demonstrations.npz', observations=observations,
                                actions=actions, episode_ids=episode_ids, phases=phases)
            (dataset / 'config.yaml').write_text(config_path_text, encoding='utf-8')
            demo_poses = [
                [0.26, 0.42, 0.02, 1.0, 0.0, 0.0, 0.0, 0.08, 0.50],
                [0.13, 0.59, 0.02, 1.0, 0.0, 0.0, 0.0, 0.08, 0.50],
            ]
            (dataset / 'metadata.json').write_text(json.dumps({
                'env_config': config['env'], 'collection_transitions': 4,
                'episodes': [
                    {'episode_id': i, 'success': True, 'expert_placement': 'placed',
                     'steps': 2, 'pose': demo_poses[i]} for i in range(2)
                ],
            }), encoding='utf-8')

            bc_run = root / 'bc-run'
            bc_run.mkdir()
            (bc_run / 'config.yaml').write_text(config_path_text, encoding='utf-8')
            shutil.copyfile(eval_path, bc_run / 'eval_set.json')
            normalizer = VecNormalize(DummyVecEnv([_PolicyFixtureEnv]), norm_obs=True,
                                      norm_reward=False, clip_obs=10.0)
            normalizer.obs_rms.update(observations)
            normalizer.training = False
            normalizer.save(str(bc_run / 'vecnormalize.pkl'))
            normalizer.close()
            bc_model = PPO('MlpPolicy', DummyVecEnv([_PolicyFixtureEnv]), n_steps=2,
                           batch_size=2, n_epochs=1, policy_kwargs={'net_arch': [64, 64]},
                           seed=0, device='cpu', verbose=0)
            bc_model.save(bc_run / 'final_model')
            bc_model.get_env().close()
            bc_vec = VecNormalize.load(str(bc_run / 'vecnormalize.pkl'),
                                       DummyVecEnv([make_env_fn(make_stack_config(config['env']))]))
            bc_vec.training = False
            from agents.common import StackingEnv
            env = StackingEnv(config=make_stack_config(config['env']))
            _, bc_records = evaluate_on_poses(env, sb3_actor(PPO.load(bc_run / 'final_model.zip', device='cpu'), bc_vec), [pose])
            env.close()
            bc_vec.close()
            write_json(bc_run / 'evaluation.json', {'episodes': bc_records})
            (bc_run / 'metadata.json').write_text(json.dumps({
                'method': 'behavior_cloning', 'seed': 0, 'dataset': str(dataset),
                'dataset_collection_transitions': 4, 'drop_failed_demos': True,
            }), encoding='utf-8')

            output = train_from_bc(
                bc_run, seed=0, total_timesteps=8, init_std=0.3,
                critic_warmup_rollouts=1, actor_lr_ramp_rollouts=1,
                bc_coef=1.0, bc_decay=1.0, bc_batch_size=2, run_dir=root / 'ppo-sustained')
            metadata = json.loads((output / 'metadata.json').read_text(encoding='utf-8'))
            self.assertEqual(metadata['finetune']['bc_decay'], 1.0)
            self.assertEqual(metadata['finetune']['critic_warmup_rollouts'], 1)
            result = evaluate_run(output, episodes=1, output=root / 'final-evaluation.json')
            self.assertEqual(result['summary']['episodes'], 1)
            self.assertEqual(len(json.loads((root / 'final-evaluation.json').read_text())['episodes']), 1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
