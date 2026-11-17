"""Guard the reward experiment against altered physics, stages or success."""
import dataclasses
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from environments.rewards import RewardState, staged_reward
from environments.stacking_env import StackConfig, StackingEnv
from environments.scripted_policy import ScriptedStackPolicy


class FlatnessTests(unittest.TestCase):
    def score(self, state, **overrides):
        settings = dict(cube_edge=.04, lift_success_height=.05, xy_tolerance=.015,
                        release_aperture=.65, reach_scale=5., align_scale=5.,
                        hover_clearance=.03, hover_radius=.05, open_weight=.2)
        settings.update(overrides)
        return staged_reward('stack', state, **settings)

    def state(self, **changes):
        s = RewardState(.01, .5, True, .03, .03, .02, False, False, True, False)
        return dataclasses.replace(s, **changes)

    def test_discount_is_smooth_bounded_and_preserves_stage_order(self):
        for stage, height in [(1,.02),(2,.05)]:
            scores = []
            for tilt in [0,5,15,30,60,90]:
                s = self.state(height=height,tilt_deg=tilt)
                _, original_stage, original = self.score(s)
                _, actual_stage, actual = self.score(s,carry_flatness_weight=.5)
                self.assertEqual(actual_stage, original_stage)
                self.assertEqual(actual_stage, stage)
                base = 2 if stage==1 else 3
                self.assertGreaterEqual(actual,base+.5*(original-base)-1e-12)
                self.assertLessEqual(actual,original)
                scores.append(actual)
                self.assertEqual(self.score(s),self.score(s,carry_flatness_weight=0))
            self.assertTrue(all(a>=b for a,b in zip(scores,scores[1:])))
        for s in [self.state(grasped=False),self.state(on_target=True),self.state(success=True)]:
            self.assertEqual(self.score(s),self.score(s,carry_flatness_weight=.5))

    def test_scripted_trajectory_physics_and_success_identical(self):
        cfg=StackConfig(task='stack',action_mode='ee',ready_pinch_xyz=(.2,.5,.08))
        trajectories=[]
        for weight in [0,.5]:
            settings=dataclasses.replace(cfg,carry_flatness_weight=weight)
            env=StackingEnv(config=settings)
            expert=ScriptedStackPolicy(settings)
            rows=[]
            try:
                obs,_=env.reset(seed=0)
                for _ in range(settings.max_steps):
                    obs,reward,done,truncated,info=env.step(expert.act(obs))
                    rows.append((obs.copy(),info['stage'],info['is_success'],reward))
                    if done or truncated:break
                self.assertTrue(info['is_success'])
            finally:env.close()
            trajectories.append(rows)
        self.assertEqual(len(trajectories[0]),len(trajectories[1]))
        for original,trial in zip(*trajectories):
            np.testing.assert_array_equal(original[0],trial[0])
            self.assertEqual(original[1:3],trial[1:3])
            self.assertLessEqual(trial[3],original[3]+1e-12)

    def test_invalid_settings_rejected(self):
        for values in [dict(carry_flatness_weight=-.1),dict(carry_flatness_weight=1.1),
                       dict(carry_flatness_weight=float('nan')),dict(carry_flatness_scale_deg=0)]:
            with self.assertRaises(ValueError):StackConfig(**values).validate()


if __name__=='__main__':unittest.main()
