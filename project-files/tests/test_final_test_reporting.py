"""Regression tests for paired final-test statistics and archived reports."""
from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path

PROJECT_FILES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_FILES))

from scripts.evaluate_final_test import exact_mcnemar, wilson  # noqa: E402


class FinalTestReportingTests(unittest.TestCase):
    def test_wilson_interval_edges_and_known_case(self):
        self.assertEqual(wilson(0, 0), [0.0, 1.0])
        self.assertEqual(wilson(0, 20)[0], 0.0)
        self.assertEqual(wilson(20, 20)[1], 1.0)
        low, high = wilson(10, 20)
        self.assertAlmostEqual(low, 0.2993, places=3)
        self.assertAlmostEqual(high, 0.7007, places=3)

    def test_exact_mcnemar_edges_and_directional_pair(self):
        self.assertEqual(exact_mcnemar(0, 0), 1.0)
        self.assertEqual(exact_mcnemar(1, 1), 1.0)
        self.assertAlmostEqual(exact_mcnemar(174, 0), 2 / 2**174)
        self.assertEqual(exact_mcnemar(174, 0), exact_mcnemar(0, 174))

    def test_committed_seed2_continuation_report_is_self_consistent(self):
        root = PROJECT_FILES.parent
        archive = root / 'results' / 'final-test-both-vsc39425-seed2-continuation-62901554'
        summary = json.loads((archive / 'summary.json').read_text(encoding='utf-8'))
        pose_set = root / 'project-files' / 'evaluation' / 'stack_test_both_vsc39425_continue_s2_v1.json'
        self.assertEqual(summary['episodes'], 200)
        self.assertEqual(summary['eval_set_sha256'], hashlib.sha256(pose_set.read_bytes()).hexdigest())

        baseline = json.loads((archive / 'fresh_baseline_s2.json').read_text(encoding='utf-8'))
        continued = json.loads((archive / 'fresh_continued_s2.json').read_text(encoding='utf-8'))
        baseline_success = [bool(row['success']) for row in baseline['episodes']]
        continued_success = [bool(row['success']) for row in continued['episodes']]
        self.assertEqual((len(baseline_success), len(continued_success)), (200, 200))
        self.assertEqual(sum(baseline_success), 1)
        self.assertEqual(sum(continued_success), 175)

        pair = summary['pairwise']['fresh_baseline_s2__vs__fresh_continued_s2']
        only_first = sum(a and not b for a, b in zip(baseline_success, continued_success))
        only_second = sum(b and not a for a, b in zip(baseline_success, continued_success))
        self.assertEqual((pair['only_first'], pair['only_second']), (only_first, only_second))
        self.assertEqual((only_first, only_second), (0, 174))
        self.assertAlmostEqual(pair['exact_mcnemar_p'], exact_mcnemar(only_first, only_second))


if __name__ == '__main__':
    unittest.main(verbosity=2)
