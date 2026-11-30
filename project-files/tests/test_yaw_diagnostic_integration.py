from __future__ import annotations

import copy
import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import gymnasium as gym
import numpy as np
import torch
import yaml
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

PROJECT_FILES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_FILES))

from agents.common import load_config
from agents.train_ppo_from_bc import BCRegularizedPPO
from scripts import yaw_failure_diagnostic as diagnostic


class FixtureEnv(gym.Env):
    observation_space = spaces.Box(-np.inf, np.inf, shape=(51,), dtype=np.float32)
    action_space = spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(51, dtype=np.float32), {}

    def step(self, action):
        return np.zeros(51, dtype=np.float32), 0.0, False, False, {}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_yaml(path: Path, payload: dict) -> None:
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding='utf-8')


def _save_policy(run_dir: Path, *, multiple_optimizer_groups: bool) -> None:
    torch.manual_seed(9001)
    model_class = BCRegularizedPPO if multiple_optimizer_groups else PPO
    model = model_class(
        'MlpPolicy',
        DummyVecEnv([FixtureEnv]),
        n_steps=2,
        batch_size=2,
        n_epochs=1,
        policy_kwargs={'net_arch': [64, 64]},
        seed=9001,
        device='cpu',
        verbose=0,
    )
    if multiple_optimizer_groups:
        model.setup_bc(
            np.zeros((2, 51), dtype=np.float32),
            np.zeros((2, 4), dtype=np.float32),
            bc_coef=1.0,
            bc_decay=0.99,
            bc_batch_size=2,
            critic_warmup_rollouts=0,
            seed=9001,
            actor_lr_ramp_rollouts=1,
        )
    model.save(run_dir / 'final_model')
    model.env.close()


def _create_miniature_runs(root: Path, *, yaw_config: dict, zero_config: dict) -> list[str]:
    datasets = {}
    normalizer_template = root / 'normalizer-template.pkl'
    normalizer_env = VecNormalize(
        DummyVecEnv([FixtureEnv]),
        norm_obs=True,
        norm_reward=False,
        clip_obs=10.0,
    )
    normalizer_env.obs_rms.update(
        np.stack([np.zeros(51), np.ones(51), np.full(51, 2.0)]).astype(np.float32))
    normalizer_env.training = False
    normalizer_env.save(str(normalizer_template))
    normalizer_env.close()

    observations = np.stack([
        np.zeros(51), np.ones(51), np.full(51, 0.25), np.full(51, 1.25),
    ]).astype(np.float32)
    actions = np.asarray([
        [-0.5, 0.0, 0.5, -1.0], [0.5, 0.0, -0.5, 1.0],
        [-0.25, 0.25, 0.5, -0.5], [0.25, -0.25, -0.5, 0.5],
    ], dtype=np.float32)
    episode_ids = np.asarray([0, 0, 1, 1], dtype=np.int64)
    phases = np.asarray([0, 1, 0, 1], dtype=np.int64)

    for arm, config in (('yaw', yaw_config), ('zero', zero_config)):
        dataset_dir = root / f'{arm}-demos'
        dataset_dir.mkdir()
        np.savez_compressed(
            dataset_dir / 'demonstrations.npz',
            observations=observations,
            actions=actions,
            episode_ids=episode_ids,
            phases=phases,
        )
        _write_yaml(dataset_dir / 'config.yaml', config)
        (dataset_dir / 'metadata.json').write_text(json.dumps({
            'env_config': config['env'],
            'dataset_seed': 8675309 if arm == 'yaw' else 8675310,
            'collection_transitions': len(observations),
        }), encoding='utf-8')
        datasets[arm] = {
            'path': dataset_dir,
            'sha256': _sha256(dataset_dir / 'demonstrations.npz'),
            'config': config,
        }

    bc_runs = {}
    for arm, dataset in datasets.items():
        for seed in range(3):
            run_dir = root / f'{arm}_bc_s{seed}'
            run_dir.mkdir()
            _write_yaml(run_dir / 'config.yaml', dataset['config'])
            shutil.copyfile(normalizer_template, run_dir / 'vecnormalize.pkl')
            _save_policy(run_dir, multiple_optimizer_groups=False)
            metadata = {
                'method': 'behavior_cloning',
                'seed': seed,
                'dataset': str(dataset['path']),
                'dataset_sha256': {'demonstrations.npz': dataset['sha256']},
            }
            (run_dir / 'metadata.json').write_text(json.dumps(metadata), encoding='utf-8')
            bc_runs[(arm, seed)] = run_dir

    run_specs = []
    for arm, dataset in datasets.items():
        for seed in range(3):
            bc_run = bc_runs[(arm, seed)]
            run_specs.append(f'{arm}_bc_s{seed}={bc_run}')
            ppo_run = root / f'{arm}_ppo_s{seed}'
            ppo_run.mkdir()
            _write_yaml(ppo_run / 'config.yaml', dataset['config'])
            shutil.copyfile(normalizer_template, ppo_run / 'vecnormalize.pkl')
            _save_policy(ppo_run, multiple_optimizer_groups=True)
            source_hashes = {
                name: _sha256(bc_run / name)
                for name in ('final_model.zip', 'vecnormalize.pkl', 'config.yaml')
            }
            metadata = {
                'method': 'ppo_from_bc',
                'seed': seed,
                'dataset': str(dataset['path']),
                'source_run': str(bc_run),
                'source_sha256': source_hashes,
            }
            (ppo_run / 'metadata.json').write_text(json.dumps(metadata), encoding='utf-8')
            run_specs.append(f'{arm}_ppo_s{seed}={ppo_run}')
    return run_specs


class MiniatureDiagnosticIntegrationTests(unittest.TestCase):
    def test_full_diagnostic_and_bc_ppo_smoke_with_real_checkpoints(self):
        source_config = load_config(PROJECT_FILES / 'configs' / 'bc_stack_both_yaw.yaml')
        yaw_config = copy.deepcopy(source_config)
        yaw_config['env']['max_steps'] = 1
        zero_config = copy.deepcopy(yaw_config)
        zero_config['env']['spawn_yaw_jitter'] = 0.0
        eval_set = diagnostic.build_paired_pose_set(yaw_config, count=1)

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            runs_dir = root / 'runs'
            runs_dir.mkdir()
            run_specs = _create_miniature_runs(
                runs_dir, yaw_config=yaw_config, zero_config=zero_config)
            eval_path = root / 'eval-set.json'
            eval_path.write_text(json.dumps(eval_set), encoding='utf-8')
            eval_hash = _sha256(eval_path)
            before_normalizers = {
                path: _sha256(path)
                for path in runs_dir.glob('*/vecnormalize.pkl')
            }
            diagnostic_output = root / 'diagnostic-output'
            smoke_output = root / 'smoke-output'
            no_training = AssertionError('The diagnostic must not call PPO.learn')

            with (
                mock.patch.object(diagnostic, 'N_CONTEXTS', 1),
                mock.patch.object(PPO, 'learn', side_effect=no_training),
            ):
                summary = diagnostic.evaluate_diagnostic(
                    eval_path, diagnostic_output, run_specs)
                smoke_summary = diagnostic.smoke_evaluate(
                    eval_path,
                    smoke_output,
                    [spec for spec in run_specs
                     if spec.startswith(('yaw_bc_s0=', 'yaw_ppo_s0='))],
                    expected_sha256=eval_hash,
                )

            self.assertEqual(set(summary['runs']), {*diagnostic.RUN_LABELS, 'scripted_expert'})
            self.assertEqual(summary['contexts'], 1)
            self.assertEqual(summary['poses_per_policy'], 2)
            for label in (*diagnostic.RUN_LABELS, 'scripted_expert'):
                payload = json.loads(
                    (diagnostic_output / f'{label}.json').read_text(encoding='utf-8'))
                self.assertEqual(len(payload['episodes']), 2)
                self.assertEqual(
                    {record['condition'] for record in payload['episodes']},
                    {'zero_yaw', 'random_yaw'},
                )
            self.assertTrue((diagnostic_output / 'summary.json').is_file())
            self.assertEqual(smoke_summary['episodes_run'], 4)
            self.assertTrue((smoke_output / 'yaw_bc_s0.json').is_file())
            self.assertTrue((smoke_output / 'yaw_ppo_s0.json').is_file())
            self.assertTrue((smoke_output / 'summary.json').is_file())
            self.assertEqual(
                before_normalizers,
                {path: _sha256(path) for path in before_normalizers},
            )


if __name__ == '__main__':
    unittest.main()
