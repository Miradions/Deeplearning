"""Regression and small real-simulator integration tests for OOD evaluation."""
from __future__ import annotations

import copy
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import yaml

PROJECT_FILES = Path(__file__).resolve().parents[1]
ROOT = PROJECT_FILES.parent
sys.path.insert(0, str(PROJECT_FILES))

from agents.common import load_config, make_env_fn, make_stack_config  # noqa: E402
from scripts import ood_generalization as ood  # noqa: E402
from scripts import validate_ood_generalization as ood_validation  # noqa: E402
from scripts.summarize_ood_analysis import render_summary  # noqa: E402
from scripts.validate_ood_generalization import validate_archive  # noqa: E402


class OODGeneralizationTests(unittest.TestCase):
    def test_condition_hash_maps_reject_missing_empty_and_invalid_entries(self):
        complete = {condition: 'a' * 64 for condition in ood.CONDITIONS}
        self.assertEqual(ood.validate_condition_hashes(complete, source='fixture'), complete)
        for invalid in ({}, {k: v for k, v in complete.items() if k != 'combined'},
                        {**complete, 'combined': ''}, {**complete, 'combined': 'z' * 64}):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    ood.validate_condition_hashes(invalid, source='fixture')

    def test_validate_split_collects_actual_sha256_for_all_conditions(self):
        with tempfile.TemporaryDirectory() as temp:
            data_dir = Path(temp)
            with mock.patch.dict(ood.SPLITS, {'development': (1234, 2)}):
                ood.prepare_split('development', data_dir)
                report = ood.validate_split(data_dir, 'development')
            expected = {condition: ood.sha256(data_dir / f'ood_development_{condition}_v1.json')
                        for condition in ood.CONDITIONS}
            self.assertEqual(report['condition_sha256'], expected)

    def test_matched_conditions_scale_positions_and_apply_c4_yaw_alias(self):
        cfg = make_stack_config(load_config(ood.BASE_CONFIG)['env'])
        latent = {'movable_dx': .01, 'movable_dy': -.02, 'target_dx': -.015,
                  'target_dy': .025, 'phi': .2, 'shift_sign': -1}
        poses = ood._condition_poses(latent, cfg)
        np.testing.assert_allclose(poses['reference'][:3], poses['yaw_symmetry_only'][:3])
        np.testing.assert_allclose(poses['position_only'][:3], poses['combined'][:3])
        self.assertAlmostEqual(poses['position_only'][0] - cfg.movable_xyz[0],
                               1.5 * (poses['reference'][0] - cfg.movable_xyz[0]))
        for alias, base in (('yaw_symmetry_only', 'reference'), ('combined', 'position_only')):
            delta = (ood.yaw_from_quaternion(poses[alias][3:7]) -
                     ood.yaw_from_quaternion(poses[base][3:7]) + np.pi) % (2 * np.pi) - np.pi
            self.assertAlmostEqual(delta, -np.pi / 2)
            self.assertAlmostEqual(ood.c4_yaw_distance(delta), 0.0)

    def test_c4_yaw_distance_handles_signed_offsets_and_symmetry_boundaries(self):
        quarter_turn = np.pi / 2
        tolerance = 1e-7
        for offset in (-quarter_turn, quarter_turn, -2 * quarter_turn, 2 * quarter_turn):
            self.assertLessEqual(ood.c4_yaw_distance(offset), tolerance)

        # Rounding quaternion components can put these just to either side of
        # the +/-45-degree canonical boundary. Both remain valid C4 aliases.
        epsilon = 1e-12
        for boundary in (np.pi / 4 - epsilon, np.pi / 4 + epsilon,
                         -np.pi / 4 - epsilon, -np.pi / 4 + epsilon):
            for offset in (-quarter_turn, quarter_turn):
                encoded = ood.yaw_from_quaternion(ood.quat_yaw(boundary + offset))
                self.assertLessEqual(ood.angular_distance(encoded, boundary + offset), tolerance)
                self.assertLessEqual(ood.c4_yaw_distance(encoded - boundary), tolerance)

        invalid = quarter_turn + 1e-4
        self.assertGreater(ood.c4_yaw_distance(invalid), tolerance)
        self.assertGreater(ood.angular_distance(.2 + invalid, .2 + quarter_turn), tolerance)

    def test_generated_yaw_aliases_are_exact_signed_c4_transformations(self):
        cfg = make_stack_config(load_config(ood.BASE_CONFIG)['env'])
        for sign in (-1, 1):
            latent = {'movable_dx': 0.0, 'movable_dy': 0.0, 'target_dx': 0.0,
                      'target_dy': 0.0, 'phi': np.pi / 4 - 1e-12,
                      'shift_sign': sign}
            poses = ood._condition_poses(latent, cfg)
            for shifted, canonical in (('yaw_symmetry_only', 'reference'),
                                       ('combined', 'position_only')):
                yaw = ood.yaw_from_quaternion(poses[shifted][3:7])
                base_yaw = ood.yaw_from_quaternion(poses[canonical][3:7])
                expected = base_yaw + sign * np.pi / 2
                self.assertLessEqual(ood.angular_distance(yaw, expected), 1e-7)
                self.assertLessEqual(ood.c4_yaw_distance(yaw - base_yaw), 1e-7)

    def test_workspace_separation_and_rotated_footprint_are_checked(self):
        cfg = make_stack_config(load_config(ood.BASE_CONFIG)['env'])
        good = ood.make_pose(.20, .50, .08, .50, .0)
        self.assertEqual(ood._range_check(good, cfg, 1.0), (True, None))
        too_close = ood.make_pose(.17, .50, .08, .50, .0)
        self.assertEqual(ood._range_check(too_close, cfg, 1.0), (False, 'minimum_separation'))
        edge = ood.make_pose(.20, .50, -.001, .50, np.pi / 4)
        ok, reason = ood._in_workspace_and_table(edge, cfg)
        self.assertFalse(ok)
        self.assertEqual(reason, 'target_pinch_outside_workspace')
        self.assertAlmostEqual(ood.footprint_half_extent(np.pi / 4, .04), np.sqrt(2) * .02)

    def test_holm_is_monotone_and_capped(self):
        adjusted = ood.holm([.001, .02, .5, .01])
        self.assertEqual(len(adjusted), 4)
        self.assertTrue(all(0 <= p <= 1 for p in adjusted))
        self.assertGreaterEqual(adjusted[0], .001)
        self.assertLessEqual(adjusted[0], adjusted[1] + adjusted[2] + adjusted[3])

    def test_miniature_end_to_end_evaluation_writes_full_pose_and_terminal_predicates(self):
        """Use a tiny real MuJoCo task and initialized SB3 policies; never call learn()."""
        import torch
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            config = load_config(ood.BASE_CONFIG)
            config['env']['max_steps'] = 1
            config_path = temp / 'mini-config.yaml'
            config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
            data_dir = temp / 'sets'
            data_dir.mkdir()
            with mock.patch.dict(ood.SPLITS, {'development': (1234, 2), 'locked': (5678, 2)}):
                ood.prepare_split('development', data_dir, config_path)
                ood.prepare_split('locked', data_dir, config_path)
                env_cfg = make_stack_config(config['env'])
                vec = VecNormalize(DummyVecEnv([make_env_fn(env_cfg)]), norm_obs=True,
                                   norm_reward=False, clip_obs=10.0)
                torch.set_num_threads(1)
                model = PPO('MlpPolicy', vec, n_steps=2, batch_size=2, n_epochs=1,
                            policy_kwargs={'net_arch': [16, 16]}, seed=19, device='cpu', verbose=0)
                source = temp / 'source'
                source.mkdir()
                model.save(source / 'final_model')
                vec.training = False
                vec.save(str(source / 'vecnormalize.pkl'))
                vec.close()
                runs, records100, records400 = {}, [], []
                for ramp in (100, 400):
                    for seed in range(3):
                        run = temp / f'ramp{ramp}_s{seed}'
                        run.mkdir()
                        shutil.copyfile(source / 'final_model.zip', run / 'final_model.zip')
                        shutil.copyfile(source / 'vecnormalize.pkl', run / 'vecnormalize.pkl')
                        (run / 'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False),
                                                        encoding='utf-8')
                        runs[f'ramp{ramp}_s{seed}'] = run
                        record = {'role': ('matched_sustained_bc_comparator' if ramp == 100
                                           else 'candidate_actor_lr_ramp400'),
                                  'seed': seed, 'run_dir': str(run),
                                  'artifacts': {name: {'sha256': ood.sha256(run / name),
                                                       'bytes': (run / name).stat().st_size}
                                                for name in ('final_model.zip', 'vecnormalize.pkl')}}
                        (records100 if ramp == 100 else records400).append(record)
                provenance = temp / 'provenance.json'
                provenance.write_text(json.dumps({'records': records100,
                                                  'candidate_records': records400}), encoding='utf-8')
                output = temp / 'mini-output'
                with mock.patch.object(PPO, 'learn', side_effect=AssertionError('evaluation must not train')):
                    report = ood.evaluate_split(data_dir, 'development', output, runs, provenance,
                                                config_path=config_path)
                self.assertEqual(len(report['episode_files']), 28)
                for path in output.glob('development_*.json'):
                    payload = json.loads(path.read_text(encoding='utf-8'))
                    self.assertEqual(len(payload['episodes']), 2)
                    for episode in payload['episodes']:
                        self.assertEqual(len(episode['initial_pose']['values']), 9)
                        terminal = episode['terminal_predicates']
                        self.assertTrue({'release', 'support', 'robot_clearance', 'alignment',
                                         'stability', 'success_detector'}.issubset(terminal))
                        self.assertEqual(episode['initial_pose']['target_yaw_rad'], 0.0)
                self.assertTrue(validate_archive(output, 'development', data_dir)['pass'])
                analysis_path = output / 'analysis.json'
                analysis = ood.analyze_archive(output, 'development', analysis_path)
                self.assertEqual(analysis['contexts'], 2)
                self.assertIn('position_capability_ramp400', analysis['criteria'])
                expected_hashes = {condition: ood.sha256(
                    data_dir / f'ood_development_{condition}_v1.json') for condition in ood.CONDITIONS}
                self.assertEqual(analysis['source_eval_set_hashes'], expected_hashes)
                self.assertEqual(ood.validate_development_analysis(
                    analysis_path, data_dir, provenance, config_path)['condition_sha256'], expected_hashes)
                with mock.patch.object(ood_validation, '_must_be_committed'):
                    preflight = ood_validation.validate_inputs(
                        ROOT, data_dir, provenance, analysis_path, config_path)
                self.assertEqual(preflight['development_gate']['condition_sha256'], expected_hashes)

                # Locked evaluation must accept the archived development gate, but
                # reject even a structurally valid edit to a development pose file
                # before creating an output archive or running any locked episode.
                tampered_sets = temp / 'altered-sets'
                shutil.copytree(data_dir, tampered_sets)
                altered = tampered_sets / 'ood_development_reference_v1.json'
                altered_payload = json.loads(altered.read_text(encoding='utf-8'))
                altered_payload['tamper_probe'] = True
                altered.write_text(json.dumps(altered_payload), encoding='utf-8')
                rejected_output = temp / 'locked-rejected'
                with self.assertRaisesRegex(ValueError, 'does not match the committed development pose files'):
                    ood.evaluate_split(tampered_sets, 'locked', rejected_output, runs,
                                       provenance, analysis_path, config_path)
                self.assertFalse(rejected_output.exists())
                with mock.patch.object(ood_validation, '_must_be_committed'):
                    with self.assertRaisesRegex(ValueError, 'does not match the committed development pose files'):
                        ood_validation.validate_inputs(
                            ROOT, tampered_sets, provenance, analysis_path, config_path)

                locked_output = temp / 'locked-accepted'
                locked_report = ood.evaluate_split(data_dir, 'locked', locked_output, runs,
                                                   provenance, analysis_path, config_path)
                self.assertTrue(locked_report['development_expert_feasibility']['gate_passed'])
                self.assertEqual(len(locked_report['episode_files']), 28)
                self.assertTrue(validate_archive(locked_output, 'locked', data_dir)['pass'])
                locked_analysis = ood.analyze_archive(locked_output, 'locked')
                markdown = render_summary(locked_analysis)
                for condition in ood.CONDITIONS:
                    self.assertIn(f'### {condition.replace("_", " ").title()}', markdown)
                self.assertIn('Paired condition comparisons', markdown)
                self.assertIn('Preregistered criteria', markdown)


if __name__ == '__main__':
    unittest.main()
