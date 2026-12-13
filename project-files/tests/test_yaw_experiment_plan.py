"""Regression checks for the matched both-cubes-random yaw comparison plan."""
from __future__ import annotations

import sys
import json
import math
import tempfile
import unittest
from pathlib import Path

import yaml

PROJECT_FILES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_FILES))
from scripts.validate_yaw_eval_sets import validate  # noqa: E402


class YawExperimentPlanTests(unittest.TestCase):
    def test_matched_configs_change_only_movable_yaw_and_training_label(self):
        root = PROJECT_FILES / 'configs'
        yaw = yaml.safe_load((root / 'bc_stack_both_yaw.yaml').read_text(encoding='utf-8'))
        control = yaml.safe_load((root / 'bc_stack_both_equal_budget.yaml').read_text(encoding='utf-8'))
        self.assertEqual(yaw['env']['spawn_yaw_jitter'], 0.7853981633974483)
        self.assertEqual(control['env']['spawn_yaw_jitter'], 0.0)
        self.assertEqual(yaw['env']['reward_mode'], control['env']['reward_mode'])
        self.assertEqual(yaw['env']['carry_flatness_weight'], control['env']['carry_flatness_weight'])
        for section in ('env', 'ppo', 'train', 'normalize', 'eval'):
            a, b = dict(yaw[section]), dict(control[section])
            if section == 'env':
                a.pop('spawn_yaw_jitter')
                b.pop('spawn_yaw_jitter')
            self.assertEqual(a, b, section)
        self.assertEqual(yaw['train']['total_timesteps'], 5_120_000)
        self.assertEqual(control['train']['total_timesteps'], 5_120_000)
        self.assertEqual(yaw['train']['seeds'], [0, 1, 2])

    def test_pose_set_validator_rejects_reused_seed(self):
        expected = {
            'jitter_x': 0.05, 'jitter_y': 0.10,
            'yaw_half_range_rad': 0.7853981633974483,
            'target_jitter_x': 0.04, 'target_jitter_y': 0.10, 'min_separation': 0.10,
        }
        with tempfile.TemporaryDirectory() as temp:
            paths = []
            offset = 0
            for role, count, seed, yaw_range in (
                    ('expert', 100, 20261201, expected['yaw_half_range_rad']),
                    ('control_expert', 100, 20261206, 0.0),
                    ('development', 50, 20261203, expected['yaw_half_range_rad']),
                    ('test', 200, 20261204, expected['yaw_half_range_rad'])):
                generator = dict(expected, seed=seed, n=count,
                                 yaw_half_range_rad=yaw_range)
                poses = []
                for index in range(count):
                    y = 0.4 + (offset + index) * 0.0004
                    yaw = 0.0 if yaw_range == 0 else 0.4
                    poses.append([0.2, y, 0.02, math.cos(yaw / 2), 0.0,
                                  0.0, math.sin(yaw / 2), 0.08, 0.5])
                offset += count
                path = Path(temp) / f'{role}.json'
                path.write_text(json.dumps({'generator': generator, 'poses': poses}), encoding='utf-8')
                paths.append((role, path))
            self.assertEqual(validate(paths), {
                'expert': 100, 'control_expert': 100, 'development': 50, 'test': 200})

            reused = json.loads(paths[-1][1].read_text(encoding='utf-8'))
            reused['generator']['seed'] = 20261201
            paths[-1][1].write_text(json.dumps(reused), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'seed .* reused'):
                validate(paths)


if __name__ == '__main__':
    unittest.main(verbosity=2)
