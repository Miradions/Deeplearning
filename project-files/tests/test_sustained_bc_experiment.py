"""Protocol and miniature end-to-end checks for sustained BC supervision."""
from __future__ import annotations

import json
import hashlib
import csv
import math
import os
import shutil
import sys
import subprocess
import tempfile
import unittest
import zipfile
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
from scripts.validate_sustained_bc_inputs import validate_evaluation_inputs, validate_training_inputs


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
    def _tracked_source_fixture(self, root: Path):
        """Build producer-faithful, separately laid out BC/PPO input directories."""
        evaluation = root / 'project-files' / 'evaluation'
        evaluation.mkdir(parents=True)
        dev_name, dev_seed, dev_n = EXPECTED['development']
        test_name, test_seed, test_n = EXPECTED['test']
        dev = _eval_set(dev_name.removesuffix('.json'), dev_seed, dev_n,
                        np.random.default_rng(dev_seed))
        test = _eval_set(test_name.removesuffix('.json'), test_seed, test_n,
                         np.random.default_rng(test_seed))
        dev_path, test_path = evaluation / dev_name, evaluation / test_name
        dev_path.write_text(json.dumps(dev), encoding='utf-8')
        test_path.write_text(json.dumps(test), encoding='utf-8')

        subprocess.run(['git', 'init', '-q', '-b', 'improving', str(root)], check=True)
        subprocess.run(['git', '-C', str(root), 'config', 'user.email', 'test@example.invalid'], check=True)
        subprocess.run(['git', '-C', str(root), 'config', 'user.name', 'Test Fixture'], check=True)
        subprocess.run(['git', '-C', str(root), 'add',
                        'project-files/evaluation/' + dev_name,
                        'project-files/evaluation/' + test_name], check=True)
        subprocess.run(['git', '-C', str(root), 'commit', '-qm', 'Fixture evaluation sets'], check=True)

        source_runs = {}
        for seed in range(3):
            dataset = root / f'dataset-{seed}'
            dataset.mkdir()
            with zipfile.ZipFile(dataset / 'demonstrations.npz', 'w') as archive:
                for name in ('observations.npy', 'actions.npy', 'episode_ids.npy', 'phases.npy'):
                    archive.writestr(name, b'fixture array')
            validation = root / f'policy-validation-{seed}.json'
            validation.write_text(json.dumps({'poses': []}), encoding='utf-8')
            dataset_config = {'eval': {'path': str(validation)}}
            (dataset / 'config.yaml').write_text(yaml.safe_dump(dataset_config), encoding='utf-8')
            dataset_metadata = {
                'dataset_sha256': hashlib.sha256((dataset / 'demonstrations.npz').read_bytes()).hexdigest(),
                'validation_sha256': hashlib.sha256(validation.read_bytes()).hexdigest(),
                'saved_config_sha256': hashlib.sha256((dataset / 'config.yaml').read_bytes()).hexdigest(),
            }
            (dataset / 'metadata.json').write_text(json.dumps(dataset_metadata), encoding='utf-8')
            bc_dir = root / f'bc-run-{seed}'
            ppo_dir = root / f'decay-run-{seed}'
            bc_dir.mkdir()
            ppo_dir.mkdir()
            (bc_dir / 'final_model.zip').write_bytes(b'BC model')
            (bc_dir / 'vecnormalize.pkl').write_bytes(b'BC normalizer')
            (bc_dir / 'eval_set.json').write_text(json.dumps(dev), encoding='utf-8')
            (bc_dir / 'config.yaml').write_text(yaml.safe_dump({
                'eval': {'episodes': dev_n, 'freq': 50_000}, 'env': {}, 'train': {}, 'ppo': {},
            }), encoding='utf-8')
            (bc_dir / 'evaluation.json').write_text(json.dumps({
                'episodes': [{'success': False} for _ in range(dev_n)],
            }), encoding='utf-8')
            # Faithful to train_bc.py: BC writes evaluation.json (and summary), not a PPO summary schema.
            (bc_dir / 'summary.json').write_text(json.dumps({'status': 'complete'}), encoding='utf-8')
            bc_dataset_hashes = {
                name: hashlib.sha256((dataset / name).read_bytes()).hexdigest()
                for name in ('demonstrations.npz', 'metadata.json', 'config.yaml')
            }
            bc_metadata = {'method': 'behavior_cloning', 'seed': seed,
                           'dataset': str(dataset), 'dataset_sha256': bc_dataset_hashes,
                           'eval_sha256': hashlib.sha256((bc_dir / 'eval_set.json').read_bytes()).hexdigest()}
            (bc_dir / 'metadata.json').write_text(json.dumps({
                **bc_metadata,
                'dataset_sha256': bc_dataset_hashes,
            }), encoding='utf-8')

            for name in ('final_model.zip', 'vecnormalize.pkl', 'eval_set.json',
                         'progress.csv', 'eval_log.csv'):
                (ppo_dir / name).write_bytes((f'PPO {name} seed {seed}').encode())
            (ppo_dir / 'config.yaml').write_text(yaml.safe_dump({
                'env': {}, 'train': {}, 'ppo': {},
            }), encoding='utf-8')
            bc_hashes = {name: hashlib.sha256((bc_dir / name).read_bytes()).hexdigest()
                         for name in ('final_model.zip', 'vecnormalize.pkl', 'config.yaml')}
            (ppo_dir / 'metadata.json').write_text(json.dumps({
                'method': 'ppo_from_bc', 'seed': seed, 'source_run': str(bc_dir),
                'source_sha256': bc_hashes,
                'finetune': {'init_std': 0.3, 'critic_warmup_rollouts': 100,
                             'actor_lr_ramp_rollouts': 100, 'bc_coef': 1.0,
                             'bc_decay': 0.99, 'bc_batch_size': 256},
            }), encoding='utf-8')
            (ppo_dir / 'summary.json').write_text(json.dumps({
                'status': 'complete', 'timesteps': 5_120_000,
            }), encoding='utf-8')
            self._write_run_log(root / f'stack-bc-62909315_{seed}.out', bc_dir)
            (root / f'ppo-both-yaw-62909317_{seed}.out').write_text(
                f'PPO_FROM_BC arm=yaw seed={seed} source={bc_dir}\nRUN_DIR={ppo_dir}\n',
                encoding='utf-8')
            source_runs[seed] = (bc_dir, ppo_dir)
        return source_runs

    @staticmethod
    def _write_run_log(path: Path, run_dir: Path):
        path.write_text(f'RUN_DIR={run_dir}\n', encoding='utf-8')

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
        self.assertIn('validate_sustained_bc_inputs.py --phase training', train)
        self.assertIn('validate_sustained_bc_inputs.py --phase evaluation', evaluate)
        self.assertIn('evaluation.json', train.split('# PPO-from-BC')[0])
        self.assertEqual(evaluate.count('evaluate_final_test.py'), 2)

    def test_comprehensive_input_validator_accepts_actual_bc_and_ppo_layouts(self):
        with tempfile.TemporaryDirectory(prefix='sustained-bc-inputs-') as temp_dir:
            root = Path(temp_dir)
            runs = self._tracked_source_fixture(root)
            for _, ppo_dir in runs.values():
                self.assertFalse((ppo_dir / 'evaluation.json').exists())
            report = validate_training_inputs(root)
            self.assertEqual(set(report), {'0', '1', '2'})
            self.assertEqual(report['1']['decay_baseline'], str(runs[1][1].resolve()))
            baseline_log = root / 'ppo-both-yaw-62909317_1.out'
            baseline_log.write_text(
                f'PPO_FROM_BC arm=yaw seed=1 source={runs[0][0]}\n'
                f'RUN_DIR={runs[1][1]}\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'tracked BC RUN_DIR'):
                validate_training_inputs(root)

    def test_evaluation_phase_validates_all_three_treatment_outputs(self):
        with tempfile.TemporaryDirectory(prefix='sustained-bc-treatment-inputs-') as temp_dir:
            root = Path(temp_dir)
            source_runs = self._tracked_source_fixture(root)
            job = '765432'
            finetune = {'init_std': 0.3, 'critic_warmup_rollouts': 100,
                        'actor_lr_ramp_rollouts': 100, 'bc_coef': 1.0,
                        'bc_decay': 1.0, 'bc_batch_size': 256}
            for seed, (bc_dir, _) in source_runs.items():
                run_dir = root / f'sustained-run-{seed}'
                run_dir.mkdir()
                for name in ('final_model.zip', 'vecnormalize.pkl'):
                    (run_dir / name).write_bytes(f'{name}-{seed}'.encode())
                (run_dir / 'config.yaml').write_text(yaml.safe_dump({
                    'env': {}, 'train': {}, 'ppo': {},
                }), encoding='utf-8')
                shutil.copyfile(bc_dir / 'eval_set.json', run_dir / 'eval_set.json')
                bc_hashes = {name: hashlib.sha256((bc_dir / name).read_bytes()).hexdigest()
                             for name in ('final_model.zip', 'vecnormalize.pkl', 'config.yaml')}
                (run_dir / 'metadata.json').write_text(json.dumps({
                    'method': 'ppo_from_bc', 'seed': seed,
                    'source_run': str(bc_dir), 'source_sha256': bc_hashes,
                    'eval_sha256': hashlib.sha256((bc_dir / 'eval_set.json').read_bytes()).hexdigest(),
                    'finetune': finetune,
                }), encoding='utf-8')
                (run_dir / 'summary.json').write_text(json.dumps({
                    'status': 'complete', 'timesteps': 5_120_000,
                }), encoding='utf-8')
                self._write_run_log(root / f'ppo-sustained-bc-{job}_{seed}.out', run_dir)
            report = validate_evaluation_inputs(root, job)
            self.assertEqual(set(report), {'0', '1', '2'})
            self.assertTrue(all('sustained_run' in item for item in report.values()))

    def test_training_launcher_initialization_accepts_distinct_producer_artifacts(self):
        bash = shutil.which('bash')
        self.assertIsNotNone(bash, 'bash must be available to execute the launcher initialization path')
        with tempfile.TemporaryDirectory(prefix='sustained-bc-launch-') as temp_dir:
            root = Path(temp_dir)
            self._tracked_source_fixture(root)
            for seed in range(3):
                env = dict(os.environ, SLURM_SUBMIT_DIR=str(root), SLURM_ARRAY_TASK_ID=str(seed),
                           SUSTAINED_BC_INIT_ONLY='1')
                result = subprocess.run([bash, str(ROOT / 'train-ppo-sustained-bc.slurm')],
                                        cwd=ROOT, env=env, text=True, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn(f'SUSTAINED_BC_TRAIN_LAUNCH_INIT=PASS seed={seed}', result.stdout)

    def test_evaluation_launcher_initialization_resolves_all_six_logged_runs(self):
        bash = shutil.which('bash')
        self.assertIsNotNone(bash, 'bash must be available to execute the launcher initialization path')
        with tempfile.TemporaryDirectory(prefix='sustained-bc-eval-launch-') as temp_dir:
            root = Path(temp_dir)
            source_runs = self._tracked_source_fixture(root)
            training_job = '654321'
            for seed, (_, decay_dir) in source_runs.items():
                sustained_dir = root / f'sustained-run-{seed}'
                sustained_dir.mkdir()
                for name in ('final_model.zip', 'vecnormalize.pkl', 'config.yaml'):
                    (sustained_dir / name).write_bytes(f'{name}-{seed}'.encode())
                self._write_run_log(root / f'ppo-sustained-bc-{training_job}_{seed}.out', sustained_dir)
            env = dict(os.environ, SLURM_SUBMIT_DIR=str(root), SLURM_JOB_ID='987654',
                       SUSTAINED_BC_INIT_ONLY='1')
            result = subprocess.run([bash, str(ROOT / 'evaluate-sustained-bc.slurm'),
                                     training_job], cwd=ROOT, env=env, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn('SUSTAINED_BC_EVAL_LAUNCH_INIT=PASS train_job=654321 policies=6', result.stdout)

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
            # Exercise the full production schedule: 100 critic-only rollouts,
            # all 400 actor-LR ramp rollouts, and one full-rate actor update.
            # At two interactions per rollout this requires 1,002 steps.
            mini_timesteps = 2 * (100 + 400 + 1)
            config['train'].update(n_envs=1, vec_env='dummy', total_timesteps=mini_timesteps, device='cpu')
            config['ppo'].update(n_steps=2, batch_size=2, n_epochs=1)
            config['eval'].update(path=str(eval_path), episodes=1, freq=10000)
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
                bc_run, seed=0, total_timesteps=mini_timesteps, init_std=0.3,
                critic_warmup_rollouts=100, actor_lr_ramp_rollouts=400,
                bc_coef=1.0, bc_decay=1.0, bc_batch_size=2, run_dir=root / 'ppo-sustained')
            metadata = json.loads((output / 'metadata.json').read_text(encoding='utf-8'))
            self.assertEqual(metadata['finetune']['bc_decay'], 1.0)
            self.assertEqual(metadata['finetune']['critic_warmup_rollouts'], 100)
            self.assertEqual(metadata['finetune']['actor_lr_ramp_rollouts'], 400)
            self.assertTrue(metadata['initial_reproduces_student'])
            self.assertEqual(metadata['initial_successes'], sum(row['success'] for row in bc_records))
            self.assertEqual(metadata['source_sha256']['vecnormalize.pkl'],
                             hashlib.sha256((bc_run / 'vecnormalize.pkl').read_bytes()).hexdigest())
            with (output / 'progress.csv').open(encoding='utf-8') as handle:
                progress = list(csv.DictReader(handle))
            # SB3 dumps rollout metrics before train() on the first iteration,
            # creating an initialization row without train/n_updates. The final
            # callback evaluates and flushes the last pending train() metrics, so
            # the last update shares a row with evaluation metrics. Classify
            # updates by train/n_updates rather than equating rows with updates.
            update_rows = [row for row in progress if row.get('train/n_updates', '').strip()]
            self.assertEqual(len(update_rows), 501)
            update_counts = [int(float(row['train/n_updates'])) for row in update_rows]
            self.assertEqual(update_counts, list(range(1, 502)))
            self.assertEqual(len(set(update_counts)), 501)
            initialization_rows = [row for row in progress if not row.get('train/n_updates', '').strip()]
            self.assertEqual(len(initialization_rows), 1)
            self.assertIs(progress[0], initialization_rows[0])
            self.assertEqual(initialization_rows[0].get('train/critic_warmup'), '')
            self.assertEqual(initialization_rows[0].get('eval/success_rate'), '')
            self.assertEqual(len(progress), len(initialization_rows) + len(update_rows))
            # The final callback's logger flush includes, rather than adds a row
            # after, the last optimization update.
            self.assertEqual(progress[-1]['train/n_updates'], '501')
            self.assertTrue(progress[-1].get('eval/success_rate', '').strip())
            self.assertTrue(math.isfinite(float(progress[-1]['eval/success_rate'])))
            self.assertEqual(sum(bool(row.get('eval/success_rate', '').strip()) for row in progress), 1)
            warmup_rows = update_rows[:100]
            ramp_rows = update_rows[100:500]
            post_ramp_rows = update_rows[500:]
            self.assertTrue(all(int(float(row['train/critic_warmup'])) == 1 for row in warmup_rows))
            self.assertTrue(all(float(row['train/actor_lr_scale']) == 0.0 for row in warmup_rows))
            self.assertTrue(all(float(row['train/bc_coef']) == 0.0 for row in warmup_rows))
            self.assertTrue(all(math.isnan(float(row['train/bc_mse'])) for row in warmup_rows))
            actor_rows = ramp_rows + post_ramp_rows
            self.assertEqual(len(ramp_rows), 400)
            self.assertEqual(len(post_ramp_rows), 1)
            self.assertTrue(all(int(float(row['train/critic_warmup'])) == 0 for row in actor_rows))
            self.assertTrue(all(float(row['train/bc_coef']) == 1.0 for row in actor_rows))
            self.assertTrue(all(math.isfinite(float(row['train/bc_mse'])) for row in actor_rows))
            expected_scales = [update / 400 for update in range(1, 401)] + [1.0]
            actual_scales = [float(row['train/actor_lr_scale']) for row in actor_rows]
            for actual, expected in zip(actual_scales, expected_scales):
                self.assertAlmostEqual(actual, expected)
            self.assertEqual(float(post_ramp_rows[0]['train/actor_lr_scale']), 1.0)
            self.assertTrue((output / 'final_model.zip').is_file())
            self.assertTrue((output / 'vecnormalize.pkl').is_file())
            output_hashes = {
                name: hashlib.sha256((output / name).read_bytes()).hexdigest()
                for name in ('final_model.zip', 'vecnormalize.pkl')
            }
            self.assertTrue(all(len(digest) == 64 for digest in output_hashes.values()))
            result = evaluate_run(output, episodes=1, output=root / 'final-evaluation.json')
            self.assertEqual(output_hashes, {
                name: hashlib.sha256((output / name).read_bytes()).hexdigest()
                for name in ('final_model.zip', 'vecnormalize.pkl')
            })
            self.assertEqual(result['summary']['episodes'], 1)
            self.assertEqual(len(json.loads((root / 'final-evaluation.json').read_text())['episodes']), 1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
