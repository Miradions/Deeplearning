"""Evaluation-only sequential reuse of the two-cube policy in one three-cube scene."""
from __future__ import annotations

import copy
import numpy as np

from .stacking_env import StackingEnv


class ThreeCubeEnv(StackingEnv):
    """Fixed blue base, dynamic red middle and green top, with a 51-value interface.

    A caller switches the active pair after the first placement. Switching never
    resets physics, teleports blocks, resets the arm or changes the normalizer.
    The unselected block remains physically present but absent from observations.
    """

    def _customize_model(self, tree):
        world = tree.getroot().find('worldbody')
        original = world.find("body[@name='box']")
        extra = copy.deepcopy(original)
        extra.set('name', 'third_box')
        extra.set('pos', '0.24 0.60 0.02')
        extra.find('joint').set('name', 'third_box_joint')
        extra.find('geom').set('name', 'third_box_geom')
        extra.find('geom').set('rgba', '0.15 0.8 0.25 1')
        # Append after both robots and the red cube: preserve their qpos addresses.
        world.append(extra)
        for key in tree.getroot().findall('keyframe/key'):
            key.set('qpos', key.get('qpos') + ' 0.24 0.60 0.02 1 0 0 0')

    def __init__(self, *args, **kwargs):
        self.placement = 1
        super().__init__(*args, **kwargs)
        m = self.physics.model
        self._red_refs = (self._move_geom, self._moving_body,
                          self._free_joint_id, self._free_qpos_adr, self._free_dof_adr)
        self._base_refs = (self._target_geom, self._target_body)
        geom = m.name2id('third_box_geom', 'geom')
        joint = m.name2id('third_box_joint', 'joint')
        self._green_refs = (geom, int(m.geom_bodyid[geom]), joint,
                            int(m.jnt_qposadr[joint]), int(m.jnt_dofadr[joint]))

    def _set_moving(self, refs):
        (self._move_geom, self._moving_body, self._free_joint_id,
         self._free_qpos_adr, self._free_dof_adr) = refs

    def reset(self, *, seed=None, options=None):
        self.placement = 1
        self._set_moving(self._red_refs)
        self._target_geom, self._target_body = self._base_refs
        super().reset(seed=seed, options=options)
        third = np.asarray((options or {}).get(
            'third_pose', [.24, .60, .02, 1, 0, 0, 0]), dtype=float)
        if third.shape != (7,) or not np.isfinite(third).all() or not np.isclose(np.linalg.norm(third[3:]), 1):
            raise ValueError('third_pose must be a finite seven-value pose with a unit quaternion')
        qadr, dadr = self._green_refs[3:]
        self._data.qpos[qadr:qadr + 7] = third
        self._data.qvel[dadr:dadr + 6] = 0
        self.physics.forward()
        return self._observation(), {'stack': self.stack_status()}

    def begin_second_placement(self):
        if self.placement != 1 or self._stable_steps < self._required_stable:
            raise RuntimeError('Second placement requires a successful first placement')
        self._target_geom, self._target_body = self._red_refs[:2]
        self._set_moving(self._green_refs)
        self.placement = 2
        self._nsteps = 0
        self._stable_steps = 0
        self._needs_reset = False
        self._episode = {key: 0.0 for key in self._episode}
        return self._observation()

    def _link_status(self, upper_refs, lower_geom, lower_body):
        geom, body, _joint, _qadr, dadr = upper_refs
        pos = np.asarray(self._data.xpos[body])
        goal = np.asarray(self._data.xpos[lower_body]) + [0, 0, self.config.cube_edge]
        pairs = np.asarray(self._data.contact.geom[:self._data.ncon])
        pairs = pairs[(pairs == geom).any(axis=1)]
        others = np.where(pairs[:, 0] == geom, pairs[:, 1], pairs[:, 0])
        robot_contact = bool(self._is_robot_geom[others].any())
        rot = self._data.xmat[body].reshape(3, 3)
        tilt = float(np.degrees(np.arccos(np.clip(np.abs(rot[2]).max(), -1, 1))))
        velocity = np.asarray(self._data.qvel[dadr:dadr + 6])
        cfg = self.config
        status = dict(supported=bool((others == lower_geom).any()),
                      xy_error=float(np.linalg.norm(pos[:2] - goal[:2])),
                      z_error=float(abs(pos[2] - goal[2])), tilt_deg=tilt,
                      linear_speed=float(np.linalg.norm(velocity[:3])),
                      angular_speed=float(np.linalg.norm(velocity[3:])),
                      robot_contact=robot_contact)
        status['stable_now'] = bool(
            status['supported'] and not robot_contact
            and status['xy_error'] <= cfg.xy_tolerance
            and status['z_error'] <= cfg.z_tolerance and tilt <= cfg.max_tilt_deg
            and status['linear_speed'] <= cfg.max_linear_speed
            and status['angular_speed'] <= cfg.max_angular_speed)
        return status

    def tower_status(self):
        middle = self._link_status(self._red_refs, *self._base_refs)
        top = self._link_status(self._green_refs, *self._red_refs[:2])
        return {'middle': middle, 'top': top,
                'stable_now': bool(middle['stable_now'] and top['stable_now'] and self._gripper_open())}

    def stack_status(self, contacts=None):
        status = super().stack_status(contacts)
        if self.placement == 2:
            tower = self.tower_status()
            status['tower'] = tower
            status['stable_now'] = bool(status['stable_now'] and tower['stable_now'])
        return status
