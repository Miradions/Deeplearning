"""Batch checks for matched yaw poses and diagnostic reporting."""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

PROJECT_FILES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_FILES))

from scripts.yaw_failure_diagnostic import (  # noqa: E402
    CONTEXT_SEED, RUN_LABELS, YAW_SEED, _paired_outcomes, _run_actor, _summarize_results,
    _terminal_predicates, build_paired_pose_set, normalize_observation, parse_run_specs,
    phase_action_disagreement, quaternion_clip_summary, smoke_evaluate,
    validate_paired_pose_set, _write_policy_result,
)
from agents.inference import load_sb3_policy_for_inference  # noqa: E402

try:
    from agents.common import OBS_LAYOUT, StackingEnv, load_config, make_stack_config  # noqa: E402
    SIM_RUNTIME_AVAILABLE = True
except ModuleNotFoundError:
    SIM_RUNTIME_AVAILABLE = False


class YawFailureDiagnosticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if SIM_RUNTIME_AVAILABLE:
            cls.config = load_config(PROJECT_FILES / 'configs' / 'bc_stack_both_yaw.yaml')
            cls.env_config = make_stack_config(cls.config['env'])

    def test_preflight_pythonpath_preserves_module_dependency_paths(self):
        launcher = PROJECT_FILES.parent / 'preflight-yaw-failure-diagnostic.slurm'
        contents = launcher.read_text(encoding='utf-8')
        assignment = 'export PYTHONPATH="$PWD/project-files${PYTHONPATH:+:$PYTHONPATH}"'
        self.assertIn(assignment, contents)
        self.assertNotIn('PYTHONPATH=project-files python', contents)

        bash = shutil.which('bash')
        if bash is None or os.name == 'nt':
            self.skipTest('POSIX Bash is unavailable for launcher environment regression')
        environment = os.environ.copy()
        environment['PYTHONPATH'] = '/vsc/module/python:/vsc/scipy-bundle/python'
        result = subprocess.run(
            [bash, '-c', f'{assignment}; printf "%s\\n" "$PYTHONPATH"'],
            cwd=PROJECT_FILES.parent,
            env=environment,
            check=True,
            capture_output=True,
            text=True,
        )
        actual = result.stdout.strip().replace('\\', '/')
        self.assertTrue(actual.endswith(
            '/project-files:/vsc/module/python:/vsc/scipy-bundle/python'
        ))

    def test_slurm_smoke_covers_bc_and_ppo_with_export_all(self):
        root = PROJECT_FILES.parent
        smoke = (root / 'smoke-yaw-failure-diagnostic.slurm').read_text(encoding='utf-8')
        diagnostic = (root / 'run-yaw-failure-diagnostic.slurm').read_text(encoding='utf-8')
        self.assertIn('#SBATCH --export=ALL', smoke)
        self.assertIn('#SBATCH --export=ALL', diagnostic)
        self.assertIn('--run "yaw_bc_s0=$bc_run_dir"', smoke)
        self.assertIn('--run "yaw_ppo_s0=$ppo_run_dir"', smoke)

    @unittest.skipUnless(SIM_RUNTIME_AVAILABLE, 'MuJoCo project environment is unavailable')
    def test_paired_pose_set_is_repeatable_and_keeps_contexts_matched(self):
        first = build_paired_pose_set(self.config, count=12)
        second = build_paired_pose_set(self.config, count=12)
        self.assertEqual(first['generator']['context_seed'], CONTEXT_SEED)
        self.assertEqual(first['generator']['yaw_seed'], YAW_SEED)
        self.assertEqual(first['pairs'], second['pairs'])
        self.assertEqual(len(first['poses']), 24)
        validate_paired_pose_set(first, self.env_config, expected_count=12)
        for pair in first['pairs']:
            zero = np.asarray(pair['zero_yaw_pose'])
            random = np.asarray(pair['random_yaw_pose'])
            np.testing.assert_array_equal(zero[3:7], [1, 0, 0, 0])
            np.testing.assert_allclose(zero[:3], random[:3], atol=0)
            np.testing.assert_allclose(zero[7:9], random[7:9], atol=0)
            self.assertLessEqual(abs(pair['random_yaw_rad']), self.env_config.spawn_yaw_jitter)

    @unittest.skipUnless(SIM_RUNTIME_AVAILABLE, 'MuJoCo project environment is unavailable')
    def test_pose_validator_rejects_mismatched_target_and_reused_seeds(self):
        payload = build_paired_pose_set(self.config, count=6)
        bad_target = copy.deepcopy(payload)
        bad_target['pairs'][0]['random_yaw_pose'][7] += 0.01
        with self.assertRaisesRegex(ValueError, 'does not match'):
            validate_paired_pose_set(bad_target, self.env_config)
        bad_seeds = copy.deepcopy(payload)
        bad_seeds['generator']['yaw_seed'] = bad_seeds['generator']['context_seed']
        with self.assertRaisesRegex(ValueError, 'reserved'):
            validate_paired_pose_set(bad_seeds, self.env_config)

    def test_run_parser_requires_the_entire_unique_checkpoint_matrix(self):
        specs = [f'{label}=runs/{label}' for label in RUN_LABELS]
        self.assertEqual(set(parse_run_specs(specs)), set(RUN_LABELS))
        with self.assertRaisesRegex(ValueError, 'missing'):
            parse_run_specs(specs[:-1])
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            parse_run_specs(specs + [specs[0]])

    def test_run_actor_uses_authoritative_quaternion_slice_for_metrics(self):
        mean = np.arange(51, dtype=np.float64)
        variance = np.full(51, 4.0, dtype=np.float64)

        class FakeNormalizer:
            obs_rms = types.SimpleNamespace(mean=mean, var=variance, count=123.0)
            epsilon = 1e-8
            clip_obs = 10.0
            norm_obs = True
            norm_reward = False

            def normalize_obs(self, observation):
                return normalize_observation(
                    observation, mean, variance, epsilon=self.epsilon,
                    clip_obs=self.clip_obs)[1]

            def close(self):
                pass

        class FakeModel:
            def predict(self, observation, deterministic):
                if not deterministic:
                    raise AssertionError('Diagnostic inference must be deterministic')
                return np.zeros(4, dtype=np.float32), None

        fake_common = types.ModuleType('agents.common')
        fake_common.OBS_LAYOUT = {'cube_quat': slice(19, 23)}
        fake_torch = types.SimpleNamespace(set_num_threads=lambda count: None)
        run = {'label': 'yaw_bc_s0', 'run_dir': Path('fake-run')}
        pair = {
            'context_id': 0,
            'zero_yaw_pose': [0.2, 0.5, 0.02, 1, 0, 0, 0, 0.08, 0.5],
            'random_yaw_pose': [0.2, 0.5, 0.02, 0.9, 0, 0, 0.4, 0.08, 0.5],
        }

        def fake_rollout(env, act, pose, *, context_id, condition, **kwargs):
            observation = np.ones(51, dtype=np.float32)
            action, q_values = act(observation)
            self.assertEqual(action.shape, (4,))
            return ({
                'condition': condition,
                'context_id': context_id,
                'success': condition == 'zero_yaw',
                'quaternion_clip_fraction': 0.0,
            }, [q_values])

        with (
            mock.patch.dict(sys.modules, {
                'torch': fake_torch,
                'agents.common': fake_common,
            }),
            mock.patch('scripts.yaw_failure_diagnostic.load_sb3_policy_for_inference',
                       return_value=FakeModel()),
            mock.patch('scripts.yaw_failure_diagnostic._load_normalizer',
                       return_value=FakeNormalizer()),
            mock.patch('scripts.yaw_failure_diagnostic.rollout_diagnostic',
                       side_effect=fake_rollout),
        ):
            result = _run_actor(object(), run, object(), [pair])

        self.assertEqual(result['normalization']['quaternion_mean'], mean[19:23].tolist())
        self.assertEqual(result['normalization']['quaternion_std'], [2.0] * 4)
        self.assertEqual(result['normalization']['quaternion_preclip']['observations'], 2)

    def test_inference_loader_ignores_multigroup_optimizer_and_preserves_actions(self):
        class FakePolicy:
            def __init__(self, observation_space, action_space, lr_schedule, device='auto'):
                self.device = device
                self.training = True
                self.weights = None

            def to(self, device):
                self.device = device
                return self

            def load_state_dict(self, state_dict, strict):
                if not strict:
                    raise AssertionError('Policy weights must load strictly')
                self.weights = state_dict['weights'].copy()

            def set_training_mode(self, training):
                self.training = training

            def predict(self, observation, deterministic=False):
                if not deterministic:
                    raise AssertionError('Inference action must be deterministic')
                return np.asarray(observation)[:4] * self.weights, None

        weights = np.asarray([0.25, -0.5, 0.75, -1.0], dtype=np.float32)
        multi_group_optimizer_state = {
            'param_groups': [
                {'params': [0, 1], 'lr': 0.00015},
                {'params': [2, 3], 'lr': 0.0003},
            ],
            'state': {},
        }
        model_data = {
            'policy_class': FakePolicy,
            'observation_space': object(),
            'action_space': object(),
            'policy_kwargs': {},
        }
        params = {
            'policy': {'weights': weights},
            'policy.optimizer': multi_group_optimizer_state,
        }
        save_util = types.ModuleType('stable_baselines3.common.save_util')
        load_from_zip_file = mock.Mock(return_value=(model_data, params, {}))
        save_util.load_from_zip_file = load_from_zip_file
        sb3_common = types.ModuleType('stable_baselines3.common')
        sb3_common.save_util = save_util
        sb3 = types.ModuleType('stable_baselines3')
        sb3.common = sb3_common

        observation = np.asarray([0.2, -0.4, 0.6, -0.8, 0.1], dtype=np.float32)
        reference_policy = FakePolicy(None, None, lambda _: 0.0)
        reference_policy.load_state_dict({'weights': weights}, strict=True)
        expected_action, _ = reference_policy.predict(observation, deterministic=True)

        with mock.patch.dict(sys.modules, {
            'stable_baselines3': sb3,
            'stable_baselines3.common': sb3_common,
            'stable_baselines3.common.save_util': save_util,
        }):
            policy = load_sb3_policy_for_inference('multi-group-checkpoint.zip')

        actual_action, _ = policy.predict(observation, deterministic=True)
        np.testing.assert_array_equal(actual_action, expected_action)
        np.testing.assert_array_equal(policy.weights, weights)
        self.assertFalse(policy.training)
        self.assertEqual(policy.device, 'cpu')
        self.assertEqual(len(params['policy.optimizer']['param_groups']), 2)
        load_from_zip_file.assert_called_once_with(
            'multi-group-checkpoint.zip', device='cpu')

    def test_smoke_evaluation_writes_policy_and_summary_json(self):
        @dataclasses.dataclass
        class FakeEnvConfig:
            spawn_yaw_jitter: float = 0.7853981633974483

        common = types.ModuleType('agents.common')

        class FakeEnv:
            def __init__(self, config):
                self.config = config

            def close(self):
                pass

        def write_json(path, payload):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(payload), encoding='utf-8')

        common.StackingEnv = FakeEnv
        common.write_json = write_json
        train_ppo = types.ModuleType('agents.train_ppo')
        train_ppo.repo_path = lambda path: Path(path).resolve()
        fake_runs = {
            'yaw_bc_s0': {
                'label': 'yaw_bc_s0', 'kind': 'bc',
                'run_dir': Path('checkpoint-bc').resolve(),
                'env_config': FakeEnvConfig(),
            },
            'yaw_ppo_s0': {
                'label': 'yaw_ppo_s0', 'kind': 'ppo',
                'run_dir': Path('checkpoint-ppo').resolve(),
                'env_config': FakeEnvConfig(),
            },
        }
        results = {
            label: {
                'records': [
                    {'condition': condition, 'success': condition == 'zero_yaw'}
                    for condition in ('zero_yaw', 'random_yaw')
                ],
                'normalization': {
                    'quaternion_mean': [0.0, 0.0, 0.0, 0.0],
                    'quaternion_std': [1.0, 1.0, 1.0, 1.0],
                    'quaternion_preclip': {'observations': 2},
                },
            }
            for label in fake_runs
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            eval_set = root / 'eval.json'
            eval_set.write_text(json.dumps({'pairs': [{'context_id': 0}]}), encoding='utf-8')
            expected_hash = hashlib.sha256(eval_set.read_bytes()).hexdigest()
            output_dir = root / 'smoke-output'
            with (
                mock.patch.dict(sys.modules, {
                    'agents.common': common,
                    'agents.train_ppo': train_ppo,
                }),
                mock.patch('scripts.yaw_failure_diagnostic._load_run',
                           side_effect=lambda label, _: fake_runs[label]),
                mock.patch('scripts.yaw_failure_diagnostic.validate_paired_pose_set'),
                mock.patch('scripts.yaw_failure_diagnostic._run_actor',
                           side_effect=lambda _, run, *__: results[run['label']]),
            ):
                summary = smoke_evaluate(
                    eval_set, output_dir,
                    ['yaw_bc_s0=checkpoint-bc', 'yaw_ppo_s0=checkpoint-ppo'],
                    expected_sha256=expected_hash,
                )

            self.assertEqual(summary['episodes_run'], 4)
            self.assertEqual(summary['eval_set_sha256'], expected_hash)
            self.assertTrue((output_dir / 'yaw_bc_s0.json').is_file())
            self.assertTrue((output_dir / 'yaw_ppo_s0.json').is_file())
            self.assertTrue((output_dir / 'summary.json').is_file())
            saved = json.loads((output_dir / 'summary.json').read_text(encoding='utf-8'))
            self.assertEqual(set(saved['policies']), set(fake_runs))
            self.assertEqual(
                saved['policies']['yaw_ppo_s0']['normalization_diagnostics'],
                results['yaw_ppo_s0']['normalization'],
            )

    def test_policy_result_writer_writes_json(self):
        common = types.ModuleType('agents.common')

        def write_json(path, payload):
            path.write_text(json.dumps(payload), encoding='utf-8')

        common.write_json = write_json
        payload = {'episodes': [{'success': True}]}
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            with mock.patch.dict(sys.modules, {'agents.common': common}):
                _write_policy_result(output_dir, 'yaw_bc_s0', payload)

            saved = json.loads((output_dir / 'yaw_bc_s0.json').read_text(encoding='utf-8'))
            self.assertEqual(saved, payload)

    def test_normalization_returns_clipped_values_and_component_rates(self):
        observation = np.zeros(51)
        observation[19:23] = [12.0, -11.0, 1.0, -1.0]
        mean = np.zeros(51)
        variance = np.ones(51)
        raw, clipped = normalize_observation(
            observation, mean, variance, epsilon=1e-8, clip_obs=10.0)
        np.testing.assert_allclose(raw[19:23], observation[19:23])
        np.testing.assert_allclose(clipped[19:23], [10.0, -10.0, 1.0, -1.0])
        summary = quaternion_clip_summary(raw[19:23][None, :], 10.0)
        np.testing.assert_allclose(summary['component_clip_fraction'], [1, 1, 0, 0])
        self.assertEqual(summary['any_component_clip_fraction'], 1.0)

    def test_phase_action_disagreement_finds_cross_phase_conflict(self):
        observations = np.zeros((20, 51), dtype=np.float32)
        actions = np.zeros((20, 4), dtype=np.float32)
        actions[10:] = 1.0
        phases = np.asarray(['approach'] * 10 + ['release'] * 10)
        result = phase_action_disagreement(
            observations, actions, np.arange(20), phases,
            np.zeros(51), np.ones(51), epsilon=1e-8, clip_obs=10,
            query_limit=20, candidate_limit=20, neighbors=10,
        )
        self.assertGreater(result['cross_phase_neighbor_pairs'], 0)
        self.assertGreater(result['cross_phase_action_rms'], 0)
        self.assertEqual(result['same_phase_action_rms'], 0.0)

    @unittest.skipUnless(SIM_RUNTIME_AVAILABLE, 'MuJoCo project environment is unavailable')
    def test_terminal_success_predicates_separate_release_contact_and_motion(self):
        observation = np.zeros(51, dtype=np.float32)
        observation[12] = 1.0
        info = {'stack': {
            'supported': True, 'released': False, 'gripper_open': True,
            'robot_contact': True, 'xy_error': 0.001, 'z_error': 0.001,
            'tilt_deg': 1.0, 'linear_speed': 0.0, 'angular_speed': 0.0,
            'stable_now': False,
        }}
        predicates = _terminal_predicates(info, observation, self.env_config)
        self.assertTrue(predicates['gripper_open'])
        self.assertTrue(predicates['robot_contact'])
        self.assertFalse(predicates['released'])
        self.assertTrue(predicates['xy_within_tolerance'])
        self.assertTrue(predicates['z_within_tolerance'])
        self.assertTrue(predicates['linear_speed_within_tolerance'])
        self.assertTrue(predicates['angular_speed_within_tolerance'])

    @unittest.skipUnless(SIM_RUNTIME_AVAILABLE, 'MuJoCo project environment is unavailable')
    def test_environment_status_exposes_terminal_predicates(self):
        env = StackingEnv(config=self.env_config)
        try:
            obs, reset_info = env.reset(seed=19)
            status = reset_info['stack']
            self.assertIn('gripper_open', status)
            self.assertIn('robot_contact', status)
            self.assertIn('linear_speed', status)
            self.assertIn('angular_speed', status)
            self.assertEqual(
                status['gripper_open'],
                obs[OBS_LAYOUT['gripper_opening']][0] >= self.env_config.release_aperture,
            )
            self.assertEqual(status['released'],
                             status['gripper_open'] and not status['robot_contact'])
            self.assertAlmostEqual(
                status['linear_speed'], np.linalg.norm(obs[OBS_LAYOUT['cube_linvel']]))
            self.assertAlmostEqual(
                status['angular_speed'], np.linalg.norm(obs[OBS_LAYOUT['cube_angvel']]))
            obs, _, _, _, info = env.step(
                np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float32))
            self.assertEqual(
                info['stack']['released'],
                info['stack']['gripper_open'] and not info['stack']['robot_contact'],
            )
        finally:
            env.close()

    def test_paired_outcomes_compute_exact_discordance_on_shared_contexts(self):
        first = [
            {'context_id': index, 'success': index < 5}
            for index in range(6)
        ]
        second = [
            {'context_id': index, 'success': index < 1}
            for index in range(6)
        ]
        result = _paired_outcomes(first, second)
        self.assertEqual((result['first_successes'], result['second_successes']), (5, 1))
        self.assertEqual((result['only_first'], result['only_second']), (4, 0))
        self.assertAlmostEqual(result['exact_mcnemar_p'], 0.125)
        with self.assertRaisesRegex(ValueError, 'exactly the same contexts'):
            _paired_outcomes(first, second[:-1])

    def test_batch_summary_applies_all_predeclared_diagnostic_flags(self):
        predicates = {
            'supported': True, 'gripper_open': True, 'released': True,
            'robot_contact': False, 'xy_within_tolerance': True,
            'z_within_tolerance': True, 'tilt_within_tolerance': True,
            'linear_speed_within_tolerance': True,
            'angular_speed_within_tolerance': True,
        }

        def episodes(label, condition, successes, clip_fraction=0.0):
            return [{
                'policy': label, 'context_id': index, 'condition': condition,
                'success': index < successes, 'max_stage': 4 if index < successes else 3,
                'timeout': index >= successes, 'steps': 100, 'final_xy_error': 0.001,
                'final_z_error': 0.001, 'final_predicates': predicates,
                'quaternion_clip_fraction': (0.0 if index < successes else clip_fraction),
            } for index in range(50)]

        records = {}
        for arm in ('yaw', 'zero'):
            for kind in ('bc', 'ppo'):
                for seed in range(3):
                    label = f'{arm}_{kind}_s{seed}'
                    if arm == 'yaw' and kind == 'bc':
                        random_successes = 15
                    elif arm == 'yaw' and kind == 'ppo':
                        random_successes = 1
                    else:
                        random_successes = 10
                    records[label] = (
                        episodes(label, 'zero_yaw', 10)
                        + episodes(label, 'random_yaw', random_successes,
                                   clip_fraction=0.1 if arm == 'yaw' and kind == 'ppo' else 0.0)
                    )

        expert = episodes('scripted_expert', 'zero_yaw', 50)
        expert += episodes('scripted_expert', 'random_yaw', 44)
        demo_metrics = {
            'yaw': {
                'same_phase_action_rms': 0.1,
                'cross_phase_action_rms': 0.4,
                'cross_to_same_action_rms_ratio': 4.0,
            },
            'zero': {
                'same_phase_action_rms': 0.1,
                'cross_phase_action_rms': 0.15,
                'cross_to_same_action_rms_ratio': 1.5,
            },
        }
        summary = _summarize_results(records, expert, {}, demo_metrics, eval_hash='test-hash')
        flags = summary['predeclared_flags']
        self.assertEqual(flags['ppo_degradation_supported_seed_count'], 3)
        self.assertTrue(flags['expert_yaw_drop_supported'])
        self.assertTrue(flags['normalization_warning'])
        self.assertTrue(flags['phase_ambiguity_screening_flag'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
