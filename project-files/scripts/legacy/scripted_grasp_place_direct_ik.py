"""Attempt one ALOHA right-arm pick-and-place using MuJoCo physics.

This is a scripted *diagnostic*, not RL training or proof of successful grasping.
It operates on the current StackingEnv physics with position actuators directly,
so it does not depend on the milestone-2 normalized action wrapper.

Usage: python project-files/scripts/test_scripted_grasp_place.py --inspect
       python project-files/scripts/test_scripted_grasp_place.py

Requirements: numpy, mujoco, and the existing StackingEnv; scipy is not required.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
import numpy as np
import mujoco

PROJECT_FILES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_FILES))
from environments.stacking_env import StackingEnv  # noqa: E402


def get_physics(env):
    """Find dm_control.Physics in the project wrapper without modifying it."""
    candidates = [env, getattr(env, 'unwrapped', None)]
    for node in list(candidates):
        if node is not None:
            candidates.extend([getattr(node, '_env', None), getattr(node, 'physics', None)])
    for node in candidates:
        if node is None:
            continue
        physics = getattr(node, 'physics', None)
        if physics is not None and hasattr(physics, 'model') and hasattr(physics, 'data'):
            return physics
        if hasattr(node, 'model') and hasattr(node, 'data'):
            return node
        inner = getattr(node, '_env', None)
        physics = getattr(inner, 'physics', None)
        if physics is not None:
            return physics
    raise RuntimeError('Cannot find Physics. Expose env.physics or env._env.physics in StackingEnv.')


def names(model, objtype):
    count = getattr(model, {'site': 'nsite', 'geom': 'ngeom', 'joint': 'njnt', 'actuator': 'nu'}[objtype])
    return [(i, model.id2name(i, objtype)) for i in range(count)]


def lookup(model, objtype, name):
    idx = model.name2id(name, objtype)
    return int(idx)


def finger_geoms(model):
    """Locate the two moving finger collision geoms."""
    available = names(model, "geom")

    left = [
        i for i, name in available
        if name and "vx300s_right/" in name
        and name.endswith("left_gripper_finger")
    ]

    right = [
        i for i, name in available
        if name and "vx300s_right/" in name
        and name.endswith("right_gripper_finger")
    ]

    if len(left) != 1 or len(right) != 1:
        print("Right-arm gripper geoms:")
        for i, name in available:
            if name and "vx300s_right/" in name:
                print(i, name)
        raise RuntimeError(
            "Could not uniquely identify both finger geoms."
        )

    return left[0], right[0]


class RobotProbe:
    def __init__(self, physics, step_dt=0.02):
        self.p = physics
        self.m = physics.model
        self.d = physics.data
        self.step_dt = step_dt
        self.finger_ids = finger_geoms(self.m)
        self.cube_geom = lookup(self.m, 'geom', 'red_box')
        self.target_geom = lookup(self.m, 'geom', 'stack_target_geom')
        # Original ALOHA: 8 actuators per arm (6 joints + 2 finger sliders).
        # Verify model actuator order rather than assume it blindly.
        if self.m.nu != 16 or self.d.ctrl.shape[0] != 16:
            raise RuntimeError(f'Expected ALOHA 16 actuators; got nu={self.m.nu}.')
        actuator_names = [n or '' for _, n in names(self.m, 'actuator')]
        self.act_names = actuator_names
        if any('left' in n.lower() for n in actuator_names[8:14]) or any(
                'right' in n.lower() for n in actuator_names[:6]):
            raise RuntimeError('Unexpected actuator order: ' + str(actuator_names))
        self.ctrl = np.asarray(self.d.ctrl).copy()
        # Hold the other arm at its initialized control targets.
        self.arm_qpos_indices = np.arange(8, 14)
        self.arm_qvel_indices = np.arange(8, 14)
        self.arm_actuator_indices = np.arange(8, 14)
        self.limit_low = np.full(6, -np.inf)
        self.limit_high = np.full(6, np.inf)
        for k, i in enumerate(self.arm_actuator_indices):
            if self.m.actuator_ctrllimited[i]:
                self.limit_low[k], self.limit_high[k] = self.m.actuator_ctrlrange[i]
        self.start_q = np.asarray(self.d.qpos)[self.arm_qpos_indices].copy()
        self.ctrl[:8] = np.asarray(self.d.ctrl)[:8]
        print('right arm start q:', np.round(self.start_q, 3))
        print('right arm actuator names:', actuator_names[8:14])
        print('finger geoms:', [self.m.id2name(i, 'geom') for i in self.finger_ids])
        print('cube start:', np.round(self.cube_xyz(), 3), 'target:', np.round(self.target_xyz(), 3))

    def cube_xyz(self):
        return np.asarray(self.d.geom_xpos[self.cube_geom]).copy()

    def target_xyz(self):
        return np.asarray(self.d.geom_xpos[self.target_geom]).copy()

    def hand_xyz(self):
        return np.mean(np.asarray(self.d.geom_xpos)[list(self.finger_ids)], axis=0)

    def hand_jacobian(self):
        model_ptr = self.m.ptr
        data_ptr = self.d.ptr
        j = np.zeros((3, self.m.nv))
        for site_id in self.finger_ids:
            jp = np.zeros((3, self.m.nv))
            jr = np.zeros((3, self.m.nv))
            mujoco.mj_jacGeom(model_ptr, data_ptr, jp, jr, int(site_id))
            j += 0.5 * jp
        return j[:, self.arm_qvel_indices]

    def tick(self, count=1):
        self.d.ctrl[:] = self.ctrl
        for _ in range(count):
            started = time.perf_counter()
            self.p.step(nstep=10)
            viewer = getattr(self, "viewer", None)
            if viewer is not None:
                if not viewer.is_running():
                    raise KeyboardInterrupt
                viewer.sync()
                time.sleep(max(0.0, 10 * float(self.m.opt.timestep) - (time.perf_counter() - started)))

    def gripper(self, opening, steps=40):
        # Upstream ALOHA uses paired linear finger actuators, NOT two copies
        # of the same positive target. 0.01844 m = closed, 0.058 m = open.
        opening = float(np.clip(opening, 0.01844, 0.058))
        self.ctrl[14] = opening
        self.ctrl[15] = -opening
        self.tick(steps)
        print('gripper command:', round(opening, 4),
              'finger geom-center distance:', round(float(np.linalg.norm(
                  self.d.geom_xpos[self.finger_ids[0]] - self.d.geom_xpos[self.finger_ids[1]])), 4))

    def move_hand(self, goal, max_steps=160, tolerance=0.018):
        goal = np.asarray(goal, dtype=float)
        for t in range(max_steps):
            delta = goal - self.hand_xyz()
            err = float(np.linalg.norm(delta))
            if err <= tolerance:
                print(f'  waypoint reached in {t} steps, error {err:.3f}m')
                return True
            J = self.hand_jacobian()
            # Damped least-squares resolved-rate IK, position-only.
            reg = 0.025
            dq = J.T @ np.linalg.solve(J @ J.T + reg**2 * np.eye(3), delta)
            dq = np.clip(dq, -0.035, 0.035)
            # Increment around current measured joint configuration; low-pass
            # via small targets, never write qpos or teleport the cube.
            measured = np.asarray(self.d.qpos)[self.arm_qpos_indices].copy()
            target_q = np.clip(measured + dq, self.limit_low, self.limit_high)
            self.ctrl[self.arm_actuator_indices] = target_q
            self.tick()
        err = float(np.linalg.norm(goal - self.hand_xyz()))
        print(f'  waypoint NOT reached after {max_steps} steps (error {err:.3f}m)')
        return False

    def contact_summary(self):
        # Enumerate actual cube/gripper contacts; do not infer grasp solely
        # from command or from cube height.
        partners = []
        for c in self.d.contact[:self.d.ncon]:
            g1, g2 = int(c.geom1), int(c.geom2)
            if self.cube_geom in (g1, g2):
                other = g2 if g1 == self.cube_geom else g1
                partners.append(self.m.id2name(other, 'geom') or f'geom#{other}')
        return sorted(set(partners))

    def stack_supported(self):
        for c in self.d.contact[:self.d.ncon]:
            if {int(c.geom1), int(c.geom2)} == {self.cube_geom, self.target_geom}:
                return True
        return False
        import numpy as np

def print_placement_state(label, physics):
    model = physics.model
    data = physics.data

    cube_id = model.name2id("red_box", "geom")
    target_id = model.name2id("stack_target_geom", "geom")

    cube = np.asarray(data.geom_xpos[cube_id]).copy()
    target = np.asarray(data.geom_xpos[target_id]).copy()

    delta = target - cube

    print(f"\n--- {label} ---")
    print(f"Cube position:   {cube.round(4)}")
    print(f"Target position: {target.round(4)}")
    print(f"XY error:        {np.linalg.norm(delta[:2]):.4f} m")
    print(f"Target offset:   {delta.round(4)}")
import numpy as np

def align_cube_over_target(
    robot,
    tolerance=0.005,
    max_attempts=6,
):
    """Align grasped cube using its measured position."""

    for attempt in range(max_attempts):
        cube = robot.cube_xyz()
        target = robot.target_xyz()

        error_xy = target[:2] - cube[:2]
        error = float(np.linalg.norm(error_xy))

        print(
            f"Alignment {attempt + 1}: "
            f"XY error = {error:.4f} m"
        )

        if error < tolerance:
            print("PASS: cube aligned with target")
            return True

        # Correct the hand position according to cube error.
        # Clamp each correction to avoid abrupt movement.
        correction = np.clip(error_xy, -0.01, 0.01)
        desired_hand = robot.hand_xyz()
        desired_hand[:2] += correction

        if not robot.move_hand(desired_hand, max_steps=220, tolerance=0.003):
            print("FAIL: alignment correction waypoint not reached")
            return False

    print("FAIL: alignment tolerance not reached")
    return False

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--viewer', action='store_true', help='Show the simulation in a real-time window')
    parser.add_argument('--inspect', action='store_true', help='Print model names only; do not actuate')
    parser.add_argument('--approach-height', type=float, default=0.12)
    parser.add_argument('--lift-height', type=float, default=0.14)
    args = parser.parse_args()

    env = StackingEnv()
    viewer = None
    try:
        env.reset(seed=42)
        p = get_physics(env)
        print('Sites:', [name for _, name in names(p.model, 'site') if name and 'right' in name.lower()])
        print('Actuators:', [name for _, name in names(p.model, 'actuator')])
        print('Cube and target geoms:', [(i,n) for i,n in names(p.model,'geom')
                                        if n and ('box' in n or 'target' in n)])
        if args.inspect:
            return

        r = RobotProbe(p)
        if args.viewer:
            import mujoco.viewer
            viewer = mujoco.viewer.launch_passive(p.model.ptr, p.data.ptr)
            viewer.cam.lookat[:] = [0.1, 0.5, 0.12]
            viewer.cam.distance = 1.3
            viewer.cam.azimuth = 90
            viewer.cam.elevation = -25
            r.viewer = viewer
        start_cube = r.cube_xyz()
        target = r.target_xyz()
        half_cube = float(r.m.geom_size[r.cube_geom, 2])
        half_target = float(r.m.geom_size[r.target_geom, 2])
        goal_center_z = target[2] + half_target + half_cube
        print('Initial hand xyz:', np.round(r.hand_xyz(), 3))
        print('Initial cube contacts:', r.contact_summary())

        # Segment 1: approach cube with gripper OPEN.
        r.gripper(0.058, steps=25)
        approach = start_cube + np.array([0., 0., args.approach_height])
        if not r.move_hand(approach):
            print('STOP: approach IK failed. Inspect end-effector site frame/reachability.')
            return
        # For gripping from above, middle of finger tip sites should align near cube center.
        grasp = start_cube + np.array([0., 0., 0.005])
        if not r.move_hand(grasp):
            print('STOP: grasp position IK failed. Check orientation/target geometry.')
            return
        r.gripper(0.01844, steps=55)
        print('Cube contacts after closing:', r.contact_summary())


        # Segment 2: lift; a real grasp should cause cube height to increase.
        lift = r.hand_xyz() + np.array([0., 0., args.lift_height])
        reached = r.move_hand(lift)
        raised = float(r.cube_xyz()[2] - start_cube[2])
        print(f'LIFT: reached_waypoint={reached}, cube_delta_z={raised:.3f}m')
        if raised < 0.04:
            print('FAIL: cube did not lift >= 0.04m. No placement attempted.')
            print('Likely causes: gripper orientation, IK, pinch clearance, or geometry.')
            return
        print_placement_state("AFTER LIFT", p)

        # Segment 3: transfer above fixed target, lower, release and retract.
        hover = np.array([target[0], target[1], goal_center_z + args.approach_height])

        if not r.move_hand(hover, max_steps=220):
            print('STOP: transfer waypoint unreachable')
            return
        print_placement_state("AFTER TRANSPORT", p)
        if not align_cube_over_target(r):
            print('STOP: cube could not be aligned within 5 mm')
            return

        print_placement_state("AFTER ALIGNMENT", p)
        # Segment 4: Lower the cube using measured cube position.
        # Do not assume that hand height equals cube height.

        # Feedback-controlled lowering:
        # Correct horizontal cube drift while descending.

        target_cube_z = goal_center_z

        max_lower_iterations = 65
        lower_step = 0.004       # 4 mm vertical correction
        max_xy_step = 0.006      # 6 mm horizontal correction
        xy_tolerance = 0.005     # 5 mm desired alignment
        safety_xy_limit = 0.025 # Abort if cube drifts too far

        contact_reached = False

        for step in range(max_lower_iterations):

            cube = r.cube_xyz()
            hand = r.hand_xyz()
            target = r.target_xyz()

            error_xy = target[:2] - cube[:2]
            xy_error = float(np.linalg.norm(error_xy))

            remaining_z = cube[2] - target_cube_z
            supported = r.stack_supported()

            print(
                f"Lowering {step + 1}: "
                f"cube_z={cube[2]:.4f}, "
                f"xy_error={xy_error:.4f}, "
                f"contact={supported}"
            )

            if supported:
                print("PASS: cube contacted target")
                contact_reached = True
                break

            if xy_error > safety_xy_limit:
                print("STOP: excessive horizontal drift")
                return

            if remaining_z <= 0.003:
                print("STOP: target height reached without support")
                break

            # Correct measured cube XY error.
            correction_xy = np.clip(
                error_xy,
                -max_xy_step,
                max_xy_step
            )

            # Move downward in small increments.
            dz = min(lower_step, max(remaining_z, 0.0))

            desired_hand = hand.copy()
            desired_hand[:2] += correction_xy
            desired_hand[2] -= dz

            # Measure cube position before movement.
            cube_before = r.cube_xyz()

            reached = r.move_hand(
                desired_hand,
                max_steps=40,
                tolerance=0.003
            )

            r.tick(2)

            # Measure actual movement and remaining waypoint error.
            cube_after = r.cube_xyz()
            hand_after = r.hand_xyz()

            actual_dz = cube_before[2] - cube_after[2]
            hand_error = float(np.linalg.norm(desired_hand - hand_after))
            new_xy_error = float(
                np.linalg.norm(r.target_xyz()[:2] - cube_after[:2])
            )

            print(
                f"  Actual downward movement: {actual_dz:.4f} m, "
                f"hand error: {hand_error:.4f} m, "
                f"XY error: {new_xy_error:.4f} m"
            )

            # Stop if the cube drifts too far.
            if new_xy_error > safety_xy_limit:
                print("STOP: excessive horizontal drift")
                return

            # A small waypoint error is acceptable if the cube
            # is physically descending toward the target.
            if not reached and not r.stack_supported():
                remaining_height = cube_after[2] - target_cube_z

                near_target = (
                    0.0 <= remaining_height <= 0.006
                    and new_xy_error <= 0.005
                )

                if near_target:
                    print(
                        "NEAR TARGET: further lowering stalled. "
                        "Proceeding to controlled release test."
                    )
                    break

                if hand_error <= 0.008 and actual_dz > 0.001:
                    print(
                        "  Continuing: cube descended despite "
                        "minor waypoint error"
                    )
                else:
                    print("STOP: lowering stalled before safe release height")
                    print_placement_state("LOWERING FAILURE", p)
                    return

        else:
            print("STOP: maximum lowering iterations exceeded")
            return

        # Permit release if the cube is either supported
        # or sufficiently close and horizontally aligned.

        cube = r.cube_xyz()
        target = r.target_xyz()

        height_error = cube[2] - goal_center_z
        xy_error = float(np.linalg.norm(cube[:2] - target[:2]))

        supported = r.stack_supported()

        near_target = (
            0.0 <= height_error <= 0.006
            and xy_error <= 0.005
        )

        print(
            f"PRE-RELEASE CHECK: "
            f"height_error={height_error:.4f}m, "
            f"xy_error={xy_error:.4f}m, "
            f"supported={supported}, "
            f"near_target={near_target}"
        )

        if not supported and not near_target:
            print("STOP: cube not correctly positioned for release")
            return

        if near_target and not supported:
            print("TEST: controlled release from near-target position")
        print_placement_state("BEFORE OPENING", p)
        supported_before_opening = r.stack_supported()
        cube = r.cube_xyz()
        target = r.target_xyz()

        height_error = cube[2] - goal_center_z
        xy_error = float(np.linalg.norm(cube[:2] - target[:2]))

        near_target = (
            0.0 <= height_error <= 0.006
            and xy_error <= 0.005
        )

        print("SUPPORT BEFORE OPENING:", supported_before_opening)
        print("HEIGHT ABOVE GOAL:", round(height_error, 5))
        print("XY ERROR:", round(xy_error, 5))

        if not supported_before_opening and not near_target:
            print("STOP: cube is neither supported nor safely aligned")
            return

        if not supported_before_opening:
            print("TEST: releasing aligned cube from near-target height")

        # Gradually open the gripper and monitor cube displacement.
        for opening in [0.024, 0.032, 0.045, 0.058]:

            r.gripper(opening, steps=15)

            cube = r.cube_xyz()
            target = r.target_xyz()

            xy_error = float(
                np.linalg.norm(cube[:2] - target[:2])
            )

            print(
                f"RELEASE: opening={opening:.3f}, "
                f"cube_z={cube[2]:.4f}, "
                f"xy_error={xy_error:.4f}, "
                f"supported={r.stack_supported()}, "
                f"contacts={r.contact_summary()}"
            )

        # Allow the cube to settle.
        r.tick(50)

        print_placement_state("AFTER OPENING", p)
        supported_after_opening = r.stack_supported()
        print(f'SUPPORT AFTER OPENING: {supported_after_opening}')
        if not supported_after_opening:
            print('STOP: cube lost target support after opening')
            return

        retract = r.hand_xyz()
        retract[2] = hover[2]
        if not r.move_hand(retract, max_steps=130):
            print('STOP: gripper retraction waypoint unreachable')
            return
        print_placement_state("AFTER RETRACTION", p)
        r.tick(100)
        cube = r.cube_xyz()
        horizontal_error = float(np.linalg.norm(cube[:2]-target[:2]))
        center_z_error = float(abs(cube[2]-goal_center_z))
        supported = r.stack_supported()
        slow = float(np.linalg.norm(np.asarray(r.d.qvel)[-6:-3])) < 0.06
        print(f'FINAL: cube={np.round(cube,3)}, xy_error={horizontal_error:.3f}m, '
              f'z_error={center_z_error:.3f}m, supported={supported}, slow={slow}')
        if supported and horizontal_error < 0.025 and center_z_error < 0.025 and slow:
            print('PASS: scripted grasp–lift–place reached a stable stack (snapshot check).')
        else:
            print('FAIL: stable stack not verified. Review waypoints and gripper contact.')
    except KeyboardInterrupt:
        pass
    finally:
        if viewer is not None:
            while viewer.is_running():
                viewer.sync()
                time.sleep(0.02)
            viewer.close()
        env.close()


if __name__ == '__main__':
    main()
