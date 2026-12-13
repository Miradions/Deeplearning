"""Hand-written expert for the end-effector action mode.

Purpose
-------
1. Prove that the task is solvable *through the same ``env.step()`` interface the
   learned policy uses*, inside the episode time limit.
2. Validate the success detector and every reward term against a trajectory whose
   outcome we know, before either is trusted in training.
3. Provide demonstrations if behaviour cloning or residual learning is needed
   (the planned fallback when PPO from scratch does not grasp).

The expert reads only the observation vector (via ``OBS_LAYOUT``); it never touches
the simulator. It is a phase machine: approach above the cube, descend, close,
lift, carry over the target, lower until the cube is supported, open, retreat.
"""
from __future__ import annotations

import numpy as np

from .stacking_env import OBS_LAYOUT, StackConfig

PHASES = ('approach', 'descend', 'close', 'lift', 'carry', 'lower', 'release', 'retreat', 'done')


class ScriptedStackPolicy:
    """Phase-machine expert for ``StackingEnv`` with ``action_mode='ee'``."""

    def __init__(self, config: StackConfig, hover_height: float = 0.10,
                 carry_clearance: float = 0.04, fine_speed: float = 0.35,
                 place_tolerance: float = 0.002):
        if config.action_mode != 'ee':
            raise ValueError("ScriptedStackPolicy drives the 'ee' action mode")
        self.config = config
        self.hover_height = hover_height        # pinch height above the cube before descending
        self.carry_clearance = carry_clearance  # cube clearance above the stacked height
        self.fine_speed = fine_speed            # fraction of full speed for precise moves
        self.place_tolerance = place_tolerance  # cube xy error accepted before lowering [m]
        self.reset()

    def reset(self) -> None:
        self.phase = 'approach'
        self.phase_steps = 0
        self.history = [('approach', 0)]        # (phase, step at which it started)
        self._t = 0
        self._grip = 1.0
        self._waypoint = None                   # latched target for move-then-settle phases
        self._settled = 0
        # How the cube reached the target: 'placed' (support contact while the gripper
        # was still closed), 'dropped' (released without support) or None (not yet).
        self.placement = None

    # ------------------------------------------------------------------ helpers
    def _goto(self, commanded, waypoint, speed: float = 1.0) -> np.ndarray:
        """Move the *commanded* pinch target straight towards ``waypoint``.

        Steering the commanded target (measured pinch + lead) rather than the
        measured pinch makes the move dead-beat: the target reaches the waypoint
        and stops, and the arm settles onto it without overshoot.
        """
        delta = (np.asarray(waypoint, dtype=np.float64) - commanded) / self.config.ee_delta_limit
        largest = float(np.max(np.abs(delta)))
        if largest > speed:
            delta *= speed / largest
        return delta

    def _switch(self, phase: str) -> None:
        self.phase = phase
        self.phase_steps = 0
        self._waypoint = None
        self._settled = 0
        self.history.append((phase, self._t))

    # ---------------------------------------------------------------------- act
    def act(self, obs: np.ndarray) -> np.ndarray:
        cfg = self.config
        obs = np.asarray(obs, dtype=np.float64)
        pinch = obs[OBS_LAYOUT['pinch_pos']]
        cube = obs[OBS_LAYOUT['cube_pos']]
        target = obs[OBS_LAYOUT['target_pos']]
        opening = float(obs[OBS_LAYOUT['gripper_opening']][0])
        left_pad, right_pad, on_target, _ = obs[OBS_LAYOUT['contacts']] > 0.5
        arm_speed = float(np.max(np.abs(obs[OBS_LAYOUT['arm_qvel']])))
        goal = target + np.array([0.0, 0.0, cfg.cube_edge])
        commanded = pinch + obs[OBS_LAYOUT['pinch_lead']]
        move = np.zeros(3)

        if self.phase == 'approach':
            self._grip = 1.0
            waypoint = np.array([cube[0], cube[1], cube[2] + self.hover_height])
            move = self._goto(commanded, waypoint)
            if np.linalg.norm(pinch[:2] - cube[:2]) < 0.004 and abs(pinch[2] - waypoint[2]) < 0.015:
                self._switch('descend')

        elif self.phase == 'descend':
            waypoint = np.array([cube[0], cube[1], cube[2]])
            move = self._goto(commanded, waypoint)
            if abs(pinch[2] - cube[2]) < 0.004 and arm_speed < 0.1:
                self._switch('close')

        elif self.phase == 'close':
            self._grip = -1.0
            if (left_pad and right_pad and self.phase_steps >= 8) or self.phase_steps >= 40:
                self._switch('lift')

        elif self.phase == 'lift':
            if cfg.task == 'lift':
                height = cfg.table_z + cfg.cube_edge / 2 + cfg.lift_success_height + 0.03
            else:
                height = goal[2] + self.carry_clearance
            if self._waypoint is None:
                self._waypoint = np.array([commanded[0], commanded[1],
                                           commanded[2] + (height - cube[2])])
            move = self._goto(commanded, self._waypoint)
            if cube[2] >= height - 0.005:
                self._switch('done' if cfg.task == 'lift' else 'carry')

        elif self.phase == 'carry':
            # Move, let the arm settle, then correct on the *measured cube* position.
            # Correcting every step instead would act faster than the waist joint
            # settles (~0.15 s) and the cube would hunt around the target.
            error_xy = goal[:2] - cube[:2]
            if self._waypoint is None:
                self._waypoint = np.array([commanded[0] + error_xy[0],
                                           commanded[1] + error_xy[1], commanded[2]])
            fine = np.linalg.norm(self._waypoint - commanded) < 0.02
            move = self._goto(commanded, self._waypoint, self.fine_speed if fine else 1.0)
            arrived = np.linalg.norm(self._waypoint - commanded) < 1e-4 and arm_speed < 0.03
            self._settled = self._settled + 1 if arrived else 0
            if self._settled >= 3:
                if np.linalg.norm(error_xy) < self.place_tolerance:
                    self._switch('lower')
                else:
                    self._waypoint = None       # re-latch with the remaining error
                    self._settled = 0

        elif self.phase == 'lower':
            if self._waypoint is None:
                self._waypoint = commanded.copy()      # hold this xy while descending
            # Aim 1 mm below the stacked height so the cube is set down, not hovered.
            drop = (cube[2] - goal[2]) + 0.001
            waypoint = np.array([self._waypoint[0], self._waypoint[1], commanded[2] - drop])
            move = self._goto(commanded, waypoint, self.fine_speed)
            if on_target:
                # Support contact while the gripper is still closed: a real place.
                self.placement = 'placed'
                self._switch('release')
            elif self.phase_steps >= 150:
                # Never reached the target cube: opening now would be a drop.
                self.placement = 'dropped'
                self._switch('release')

        elif self.phase == 'release':
            self._grip = 1.0
            # Pull the commanded target back onto the arm so it stops pressing down.
            move = self._goto(commanded, pinch)
            if (opening >= cfg.release_aperture and not left_pad and not right_pad
                    and self.phase_steps >= 5) or self.phase_steps >= 60:
                self._switch('retreat')

        elif self.phase == 'retreat':
            if self._waypoint is None:
                self._waypoint = np.array([commanded[0], commanded[1], goal[2] + 0.10])
            move = self._goto(commanded, self._waypoint, self.fine_speed)
            if pinch[2] >= self._waypoint[2] - 0.01:
                self._switch('done')

        self.phase_steps += 1
        self._t += 1
        return np.array([move[0], move[1], move[2], self._grip], dtype=np.float32)
