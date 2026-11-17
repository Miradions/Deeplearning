"""Check the gripper-snap post-processing and paired statistics without simulation."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agents.evaluate_gripper_snap import GripperCounter, exact_mcnemar, snap_gripper


class GripperSnapTests(unittest.TestCase):
    def test_only_gripper_changes(self):
        raw = np.array([0.3, -0.7, 0.05, -0.2], dtype=np.float32)
        out = snap_gripper(raw)
        np.testing.assert_array_equal(out[:3], raw[:3])
        self.assertEqual(out[3], -1.0)
        self.assertEqual(snap_gripper([0, 0, 0, 0.0])[3], 1.0)
        self.assertEqual(snap_gripper([0, 0, 0, 0.4])[3], 1.0)
        self.assertEqual(raw[3], np.float32(-0.2))  # input is not modified

    def test_counter_passthrough_and_stats(self):
        actions = iter([np.array([0, 0, 0, -1.0]), np.array([0, 0, 0, -0.3]),
                        np.array([0, 0, 0, 0.9])])
        control = GripperCounter(lambda obs: next(actions), snap=False)
        self.assertEqual(control(None)[3], -1.0)
        self.assertAlmostEqual(float(control(None)[3]), -0.3, places=6)
        self.assertAlmostEqual(float(control(None)[3]), 0.9, places=6)
        stats = control.stats()
        self.assertEqual(stats['steps'], 3)
        self.assertAlmostEqual(stats['fraction_raw_abs_grip_lt_0_5'], 1 / 3)
        self.assertAlmostEqual(stats['fraction_raw_abs_grip_lt_0_999'], 2 / 3)

    def test_exact_mcnemar(self):
        self.assertEqual(exact_mcnemar(0, 0), 1.0)
        self.assertAlmostEqual(exact_mcnemar(10, 0), 2 / 2 ** 10)
        self.assertAlmostEqual(exact_mcnemar(3, 3), 1.0)


if __name__ == '__main__':
    unittest.main()
