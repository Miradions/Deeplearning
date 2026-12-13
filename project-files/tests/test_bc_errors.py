"""Check descriptive teacher-error metrics without simulator rollouts."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agents.audit_bc_errors import describe


class TeacherErrorTests(unittest.TestCase):
    def test_metrics_counts_bias_and_thresholds(self):
        inputs = np.zeros((3, 51))
        inputs[0, 12] = 11.
        actions = np.array([[0, 0, 1, 1], [.5, 0, 0, -1], [0, -.5, 0, 1]])
        predictions = np.array([[.02, 0, .5, -.2], [.4, .1, 0, -.7], [0, -.2, .01, .5]])
        result = describe(inputs, predictions, actions, np.array([0, 0, 1]),
                          np.ones(3, dtype=bool), clip_obs=10., norm_obs=True, release_aperture=.65)
        self.assertEqual(result['transitions'], 3)
        self.assertEqual(result['episodes'], 2)
        np.testing.assert_allclose(result['raw_mean_mse_by_action'], np.mean((predictions-actions)**2,axis=0))
        np.testing.assert_allclose(result['raw_mean_signed_bias_by_action'], np.mean(predictions-actions,axis=0))
        self.assertEqual(result['gripper_wrong_sign_count'], 1)
        self.assertAlmostEqual(result['gripper_wrong_sign_fraction'], 1/3)
        self.assertEqual(result['teacher_open_but_predicted_command_below_release_fraction'], .5)
        self.assertAlmostEqual(result['observation_fraction_values_beyond_clip'], 1/(3*51))
        self.assertAlmostEqual(result['observation_fraction_rows_any_beyond_clip'], 1/3)
        self.assertEqual(result['motion_errors']['dx']['teacher_near_zero_count'], 2)
        self.assertEqual(result['motion_errors']['dx']['fraction_abs_prediction_gt_0.01_when_teacher_near_zero'], .5)
        self.assertEqual(result['motion_errors']['dx']['nonzero_target_sign_agreement_fraction'], 1.)

    def test_absent_phase_has_no_division_and_normalization_off(self):
        a = np.zeros((1,4))
        no_rows = describe(np.zeros((1,51)),a,a,np.array([0]),np.zeros(1,dtype=bool),
                           clip_obs=10.,norm_obs=True,release_aperture=.65)
        self.assertEqual(no_rows,dict(transitions=0,episodes=0,metrics=None))
        result = describe(np.ones((1,51))*100,a,a,np.array([0]),np.ones(1,dtype=bool),
                          clip_obs=10.,norm_obs=False,release_aperture=.65)
        self.assertEqual(result['observation_fraction_values_beyond_clip'],0.)
        self.assertIsNone(result['gripper_wrong_sign_fraction'])


if __name__=='__main__':unittest.main()
