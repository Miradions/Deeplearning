"""Kinematics for one ALOHA (ViperX 300s) arm: pinch point, Jacobian, top-down IK.

Why this module exists
----------------------
The first scripted controller servoed the *average of the two finger geom
centres*. Those centres sit about 6 cm behind the fingertips, so "hand at cube
centre + 5 mm" drove the finger bodies into the cube, and nothing held the wrist
orientation. Two things are defined here once and reused by the environment, the
scripted expert and the tests:

* the **pinch point**: a fixed point on the gripper approach axis, between the
  finger pads, 15 mm behind the fingertips;
* a **top-down pose family**: with ``forearm_roll = 0`` the arm is planar, so the
  gripper pitch is ``shoulder + elbow + wrist_angle``. Fixing that sum to pi/2
  keeps the gripper pointing straight down *exactly*, with no orientation
  feedback loop. The three remaining free joints (waist, shoulder, elbow) map
  one-to-one onto the pinch position, which makes the IK a 3x3 problem.

All IK runs on a private scratch ``MjData`` so the live simulation is never
touched (no ``qpos`` writes, no teleporting).
"""
from __future__ import annotations

import mujoco
import numpy as np

ARM_JOINTS = ('waist', 'shoulder', 'elbow', 'forearm_roll', 'wrist_angle', 'wrist_rotate')
WAIST, SHOULDER, ELBOW, FOREARM_ROLL, WRIST_ANGLE, WRIST_ROTATE = range(6)

# Measured from the finger meshes in the gripper_link frame (see
# scripts/inspect_model.py): fingers span x = 0.0637 .. 0.1537 m, inner pad faces
# are the planes y = +-(q_finger - 0.0224) m. The pinch point is 15 mm behind the
# tips, so "pinch at the centre of a 4 cm cube resting on the table" leaves the
# fingertips 5 mm above the table.
FINGERTIP_X = 0.1537
PINCH_X = 0.1387
TOP_DOWN_PITCH = np.pi / 2


class ArmKinematics:
    """Forward kinematics, Jacobian and top-down IK for one arm of the bimanual model."""

    def __init__(self, model: mujoco.MjModel, arm: str = 'right'):
        if arm not in ('left', 'right'):
            raise ValueError('arm must be left or right')
        self.model = model
        self._scratch = mujoco.MjData(model)
        prefix = f'vx300s_{arm}/'

        def _id(kind, name):
            idx = mujoco.mj_name2id(model, kind, prefix + name)
            if idx < 0:
                raise RuntimeError(f'Model has no {prefix + name}')
            return idx

        self.gripper_body = _id(mujoco.mjtObj.mjOBJ_BODY, 'gripper_link')
        joint_ids = np.array([_id(mujoco.mjtObj.mjOBJ_JOINT, n) for n in ARM_JOINTS])
        self.qpos_adr = model.jnt_qposadr[joint_ids].astype(int)
        self.dof_adr = model.jnt_dofadr[joint_ids].astype(int)
        self.lower = model.jnt_range[joint_ids, 0].copy()
        self.upper = model.jnt_range[joint_ids, 1].copy()
        finger_ids = np.array([_id(mujoco.mjtObj.mjOBJ_JOINT, n)
                               for n in ('left_finger', 'right_finger')])
        self.finger_qpos_adr = model.jnt_qposadr[finger_ids].astype(int)
        self.finger_dof_adr = model.jnt_dofadr[finger_ids].astype(int)
        self._offset = np.array([PINCH_X, 0.0, 0.0])
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))

    # ------------------------------------------------------------------ live state
    def pinch_position(self, data: mujoco.MjData) -> np.ndarray:
        """World position of the pinch point for the given (live) simulation data."""
        rot = data.xmat[self.gripper_body].reshape(3, 3)
        return data.xpos[self.gripper_body] + rot @ self._offset

    def gripper_rotation(self, data: mujoco.MjData) -> np.ndarray:
        """3x3 world rotation of gripper_link. Columns: approach (x), closing (y), normal (z)."""
        return data.xmat[self.gripper_body].reshape(3, 3).copy()

    def joint_positions(self, data: mujoco.MjData) -> np.ndarray:
        return data.qpos[self.qpos_adr].copy()

    def joint_velocities(self, data: mujoco.MjData) -> np.ndarray:
        return data.qvel[self.dof_adr].copy()

    # --------------------------------------------------------------- scratch model
    def _set_scratch(self, q: np.ndarray) -> None:
        self._scratch.qpos[self.qpos_adr] = q
        mujoco.mj_kinematics(self.model, self._scratch)

    def forward(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pinch position and gripper rotation for arm joint angles ``q`` (6,)."""
        self._set_scratch(np.asarray(q, dtype=np.float64))
        rot = self._scratch.xmat[self.gripper_body].reshape(3, 3).copy()
        return self._scratch.xpos[self.gripper_body] + rot @ self._offset, rot

    def position_and_jacobian(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pinch position and its 3x6 Jacobian with respect to the six arm joints."""
        self._set_scratch(np.asarray(q, dtype=np.float64))
        mujoco.mj_comPos(self.model, self._scratch)
        rot = self._scratch.xmat[self.gripper_body].reshape(3, 3)
        point = self._scratch.xpos[self.gripper_body] + rot @ self._offset
        mujoco.mj_jac(self.model, self._scratch, self._jacp, self._jacr, point, self.gripper_body)
        return point, self._jacp[:, self.dof_adr].copy()

    def position_jacobian(self, q: np.ndarray) -> np.ndarray:
        """3x6 Jacobian of the pinch position with respect to the six arm joints."""
        return self.position_and_jacobian(q)[1]

    # ------------------------------------------------------------- top-down family
    def top_down_joints(self, free: np.ndarray, yaw: float = 0.0) -> np.ndarray:
        """Full 6-joint configuration for free joints (waist, shoulder, elbow).

        ``wrist_angle`` closes the pitch sum to pi/2 (gripper straight down) and
        ``wrist_rotate`` follows the waist, so the finger closing axis keeps a
        constant direction in the world while the arm sweeps. ``yaw`` rotates the
        closing axis about the vertical.
        """
        waist, shoulder, elbow = (float(v) for v in free)
        return np.array([waist, shoulder, elbow, 0.0,
                         TOP_DOWN_PITCH - shoulder - elbow, waist + yaw])

    def _top_down_update(self, target, q, yaw, eye):
        """One damped Gauss-Newton step. Returns (new q, position at old q, error at old q)."""
        position, jac = self.position_and_jacobian(q)
        error = target - position
        # Chain rule through the coupling: wrist_rotate moves with the waist,
        # wrist_angle moves against shoulder and elbow.
        reduced = np.empty((3, 3))
        reduced[:, 0] = jac[:, WAIST] + jac[:, WRIST_ROTATE]
        reduced[:, 1] = jac[:, SHOULDER] - jac[:, WRIST_ANGLE]
        reduced[:, 2] = jac[:, ELBOW] - jac[:, WRIST_ANGLE]
        step = reduced.T @ np.linalg.solve(reduced @ reduced.T + eye, error)
        new_q = self._clip(self.top_down_joints(
            (q[WAIST] + step[0], q[SHOULDER] + step[1], q[ELBOW] + step[2]), yaw))
        return new_q, position, error

    def top_down_step(self, target: np.ndarray, q: np.ndarray, yaw: float = 0.0,
                      damping: float = 1e-3) -> np.ndarray:
        """Move a top-down configuration one Gauss-Newton step towards ``target``.

        This is what the environment calls once per control step. A pinch target
        moves at most ~1.7 cm per step, where one step leaves a residual well
        under a millimetre, and that residual is part of the error the next call
        corrects, so it never accumulates.
        """
        return self._top_down_update(np.asarray(target, dtype=np.float64), q, yaw,
                                     damping ** 2 * np.eye(3))[0]

    def solve_top_down(self, target: np.ndarray, q_init: np.ndarray, yaw: float = 0.0,
                       iterations: int = 50, damping: float = 1e-3,
                       tolerance: float = 1e-6) -> tuple[np.ndarray, np.ndarray, float]:
        """Top-down joint configuration whose pinch point is at ``target``.

        Damped Gauss-Newton on the three free joints, warm-started from
        ``q_init`` so the solution stays on the same (elbow-up) branch. Joint
        limits are enforced by clipping. Returns the configuration, the pinch
        position it actually reaches and the remaining position error in metres;
        a non-zero error means the target is outside the top-down workspace.
        """
        target = np.asarray(target, dtype=np.float64)
        q = self._clip(self.top_down_joints(
            (q_init[WAIST], q_init[SHOULDER], q_init[ELBOW]), yaw))
        eye = damping ** 2 * np.eye(3)
        for _ in range(iterations):
            new_q, position, error = self._top_down_update(target, q, yaw, eye)
            if float(error @ error) < tolerance ** 2:
                return q, position, float(np.sqrt(error @ error))
            q = new_q
        position = self.forward(q)[0]
        error = target - position
        return q, position, float(np.sqrt(error @ error))

    def _clip(self, q: np.ndarray) -> np.ndarray:
        return np.minimum(np.maximum(q, self.lower), self.upper)
