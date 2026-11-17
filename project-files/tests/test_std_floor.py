"""Check the optional observation standard-deviation floor without simulation."""
from pathlib import Path
import sys
import unittest

import numpy as np
from stable_baselines3.common.running_mean_std import RunningMeanStd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agents.train_bc import PHYSICAL_STD_FLOORS, apply_std_floor
from environments.stacking_env import OBS_LAYOUT


class StdFloorTests(unittest.TestCase):
    def test_only_inputs_below_floor_change(self):
        rms = RunningMeanStd(shape=(51,))
        rms.var = np.ones(51)
        quat = OBS_LAYOUT['cube_quat']
        rms.var[quat] = 1e-8
        rms.var[OBS_LAYOUT['pinch_to_cube'].start] = .003 ** 2   # above the .002 floor
        mean = rms.mean.copy()
        changed = apply_std_floor(rms)
        self.assertEqual([c['index'] for c in changed], list(range(quat.start, quat.stop)))
        np.testing.assert_allclose(np.sqrt(rms.var[quat]), PHYSICAL_STD_FLOORS['cube_quat'])
        self.assertAlmostEqual(float(np.sqrt(rms.var[OBS_LAYOUT['pinch_to_cube'].start])), .003)
        np.testing.assert_array_equal(rms.mean, mean)
        self.assertTrue(all(c['group'] == 'cube_quat' for c in changed))

    def test_floors_cover_all_groups(self):
        self.assertEqual(set(PHYSICAL_STD_FLOORS), set(OBS_LAYOUT))


if __name__ == '__main__':
    unittest.main()
