"""Check seed aggregation, export provenance and actual benchmark transition counting."""
from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_FILES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_FILES))
from agents.common import load_config  # noqa: E402
from scripts.benchmark_env import benchmark  # noqa: E402
from scripts.plot_results import METRICS, aggregate, export_figures  # noqa: E402


class LocalToolsTests(unittest.TestCase):
    def test_seed_variation_and_shared_support(self):
        runs = [
            {'seed': 0, 'steps': np.array([10, 20, 30]),
             'metrics': {name: np.array([0., 0.5, 1.]) for name in METRICS}},
            {'seed': 1, 'steps': np.array([20, 30, 40]),
             'metrics': {name: np.array([0., 0.5, 1.]) for name in METRICS}},
        ]
        result = aggregate(runs)
        np.testing.assert_array_equal(result['steps'], [20, 30])
        np.testing.assert_allclose(result['mean']['success_rate'], [0.25, 0.75])
        np.testing.assert_allclose(result['std']['success_rate'], [0.5 / np.sqrt(2)] * 2)
        with self.assertRaisesRegex(ValueError, 'distinct seeds'):
            aggregate([runs[0], runs[0]])
        one_seed = aggregate(runs[:1])
        np.testing.assert_array_equal(one_seed['std']['success_rate'], [0, 0, 0])

    def test_no_fabricated_results_when_no_training_data(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with contextlib.redirect_stdout(io.StringIO()):
                rows = export_figures(root, root / 'review')
            self.assertEqual(rows, [])
            report = (root / 'review/report.md').read_text(encoding='utf-8')
            self.assertIn('No eligible training results yet', report)
            self.assertFalse((root / 'review/learning_curves.png').exists())

    def test_real_benchmark_counts_aggregate_transitions(self):
        config = load_config(PROJECT_FILES / 'configs/smoke.yaml')
        with contextlib.redirect_stdout(io.StringIO()):
            result = benchmark(config, [1], steps=3, warmup=1, repeats=2)
        self.assertEqual(len(result['results']), 2)
        self.assertFalse(result['rendering'])
        self.assertEqual(result['policy'], 'pregenerated_uniform_random_actions')
        for record in result['results']:
            self.assertEqual(record['transitions'], 3)
            self.assertGreater(record['seconds'], 0)
            self.assertAlmostEqual(record['steps_per_second'], 3 / record['seconds'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
