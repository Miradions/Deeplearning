"""Two-cube ALOHA environment with one active arm and a stable-stack detector.

Milestone 3: integrates the robot, a static target cube and a movable cube in ONE
MuJoCo simulation. No learned policy or grasping ability is implied.

Requires the VSC Gym-ALOHA fork layout checked in the previous milestones.
"""
from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from dm_control import mujoco
from dm_control.rl import control
from gymnasium import spaces
from gym_aloha.constants import ASSETS_DIR, DT, START_ARM_POSE
from gym_aloha.tasks.sim import BimanualViperXTask


@dataclass(frozen=True)
class StackConfig:
    # Upstream transfer cube side is 0.04 m; its usual table centre height is 0.05 m.
    cube_edge: float = 0.04
    target_xyz: tuple[float, float, float] = (0.08, 0.50, 0.05)
    movable_xyz: tuple[float, float, float] = (0.20, 0.50, 0.05)
    xy_tolerance: float = 0.015
    z_tolerance: float = 0.009
    max_linear_speed: float = 0.03
    max_angular_speed: float = 0.5
    release_aperture: float = 0.65
    settling_seconds: float = 0.20
    max_steps: int = 300
    joint_delta_limit: float = 0.15


class StackingTask(BimanualViperXTask):
    """Uses upstream 14-D -> 16-actuator mapping without upstream transfer rewards."""

    def __init__(self, config: StackConfig):
        super().__init__()
        self.config = config
        self.initial_movable_pose = np.array(
            [*config.movable_xyz, 1.0, 0.0, 0.0, 0.0], dtype=np.float64
        )

    def initialize_episode(self, physics):
        # Updating the named free joint does not assume fixed qpos[16:] offsets.
        joint_id = physics.model.name2id('red_box_joint', 'joint')
        qadr = int(physics.model.jnt_qposadr[joint_id])
        with physics.reset_context():
            physics.data.qpos[:16] = START_ARM_POSE
            physics.data.ctrl[:] = START_ARM_POSE
            physics.data.qpos[qadr:qadr + 7] = self.initial_movable_pose
            physics.data.qvel[:] = 0
        super().initialize_episode(physics)

    def get_observation(self, physics):
        # Do not call the upstream observation method: it renders three cameras.
        return {
            'qpos': self.get_qpos(physics),
            'qvel': self.get_qvel(physics),
            'env_state': self.get_env_state(physics),
        }

    @staticmethod
    def get_env_state(physics):
        jid = physics.model.name2id('red_box_joint', 'joint')
        i = int(physics.model.jnt_qposadr[jid])
        return np.asarray(physics.data.qpos[i:i + 7]).copy()

    def get_reward(self, physics):
        # Upstream dm_control environment expects a task reward; the public
        # Gymnasium wrapper computes the actual stacking reward separately.
        return 0.0


class StackingEnv(gym.Env):
    """Single active arm, two cubes, low-dimensional state and success logic.

    Action: 6 normalized joint offsets relative to reset pose, plus a gripper
    command in [-1, 1] (-1 closed, +1 open). No inverse kinematics yet.

    Observation: 14 robot qpos, 14 qvel, 3 movable XYZ, 3 target XYZ,
    3 relative XYZ, 3 movable translational velocity, 1 support-contact flag,
    1 open-gripper flag = 42 float32 values.
    """
    metadata = {'render_modes': ['rgb_array']}

    def __init__(self, arm='right', config: StackConfig | None = None):
        super().__init__()
        if arm not in ('left', 'right'):
            raise ValueError('arm must be left or right')
        self.arm = arm
        self.config = config or StackConfig()
        if self.config.max_steps <= 0 or self.config.settling_seconds <= 0:
            raise ValueError('max_steps and settling_seconds must be positive')
        self.offset = 7 if arm == 'right' else 0

        # Load the original ALOHA model using MuJoCo's native XML compiler.
        # Create a temporary asset tree so the upstream files remain unchanged.

        assets_dir = Path(ASSETS_DIR).resolve()

        with tempfile.TemporaryDirectory(prefix="aloha_stack_") as tmp:
            temp_dir = Path(tmp)

            # Link upstream assets without duplicating their contents.
            # The scene XML is the only file we modify.
            for asset in assets_dir.iterdir():
                if asset.name == "scene.xml":
                    continue

                (temp_dir / asset.name).symlink_to(
                    asset.resolve(),
                    target_is_directory=asset.is_dir()
                )

            # Parse the original shared scene.
            tree = ET.parse(assets_dir / "scene.xml")
            scene_root = tree.getroot()

            worldbody = scene_root.find("worldbody")
            if worldbody is None:
                raise RuntimeError(
                    "Upstream scene.xml has no <worldbody> element"
                )

            # Insert the stationary target cube.
            target = ET.SubElement(
                worldbody,
                "body",
                {
                    "name": "stack_target",
                    "pos": " ".join(map(str, self.config.target_xyz))
                }
            )

            h = self.config.cube_edge / 2.0

            ET.SubElement(
                target,
                "geom",
                {
                    "name": "stack_target_geom",
                    "type": "box",
                    "size": f"{h} {h} {h}",
                    "rgba": "0.15 0.35 0.95 1",
                    "friction": "1 0.005 0.0001",
                    "condim": "4"
                }
            )

            # Write only the modified shared scene.
            tree.write(
                temp_dir / "scene.xml",
                encoding="unicode",
                xml_declaration=True
            )

            # MuJoCo resolves the original XML includes and mesh assets.
            physics = mujoco.Physics.from_xml_path(
                str(temp_dir / "bimanual_viperx_transfer_cube.xml")
            )

        task = StackingTask(self.config)
        self._dm_env = control.Environment(
            physics, task, time_limit=float('inf'),
            control_timestep=DT, n_sub_steps=None, flat_observation=False,
        )
        self.physics = physics
        self._task = task

        self._move_geom = physics.model.name2id('red_box', 'geom')
        self._target_geom = physics.model.name2id('stack_target_geom', 'geom')
        self._moving_body = int(physics.model.geom_bodyid[self._move_geom])
        self._target_body = int(physics.model.geom_bodyid[self._target_geom])
        self._free_joint_id = physics.model.name2id('red_box_joint', 'joint')
        self._free_dof_adr = int(physics.model.jnt_dofadr[self._free_joint_id])
        self._neutral = None
        self._nsteps = 0
        self._stable_steps = 0
        self.action_space = spaces.Box(-1.0, 1.0, shape=(7,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(42,), dtype=np.float32)

    def _support_contact(self) -> bool:
        a, b = self._move_geom, self._target_geom
        return any(
            {int(c.geom1), int(c.geom2)} == {a, b}
            for c in self.physics.data.contact[:self.physics.data.ncon]
        )

    def _cube_xyz(self):
        return np.asarray(self.physics.data.xpos[self._moving_body]).copy()

    def _target_xyz(self):
        return np.asarray(self.physics.data.xpos[self._target_body]).copy()

    def _gripper_open(self):
        qpos = BimanualViperXTask.get_qpos(self.physics)
        return bool(qpos[self.offset + 6] >= self.config.release_aperture)

    def _cube_gripper_contact(self):
        # Does any movable cube geom touch ANY gripper finger geom?
        # This is conservative: gripper contacts prevent declaring release.
        for c in self.physics.data.contact[:self.physics.data.ncon]:
            other = None
            if c.geom1 == self._move_geom:
                other = int(c.geom2)
            elif c.geom2 == self._move_geom:
                other = int(c.geom1)
            if other is not None:
                name = self.physics.model.id2name(other, 'geom') or ''
                if 'gripper_finger' in name:
                    return True
        return False

    def stack_status(self) -> dict:
        move, target = self._cube_xyz(), self._target_xyz()
        vel = np.asarray(self.physics.data.qvel[self._free_dof_adr:self._free_dof_adr + 6])
        xy_error = float(np.linalg.norm(move[:2] - target[:2]))
        z_error = float(abs((move[2] - target[2]) - self.config.cube_edge))
        supported = self._support_contact()
        released = self._gripper_open() and not self._cube_gripper_contact()
        stable_now = bool(
            supported and released
            and xy_error <= self.config.xy_tolerance
            and z_error <= self.config.z_tolerance
            and np.linalg.norm(vel[:3]) <= self.config.max_linear_speed
            and np.linalg.norm(vel[3:]) <= self.config.max_angular_speed
        )
        return {
            'supported': supported, 'released': released,
            'xy_error': xy_error, 'z_error': z_error,
            'stable_now': stable_now,
        }

    def _observation(self):
        qpos = BimanualViperXTask.get_qpos(self.physics)
        qvel = BimanualViperXTask.get_qvel(self.physics)
        move, target = self._cube_xyz(), self._target_xyz()
        v = self.physics.data.qvel[self._free_dof_adr:self._free_dof_adr + 3]
        return np.concatenate([
            qpos, qvel, move, target, move - target, v,
            [float(self._support_contact()), float(self._gripper_open())],
        ]).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options and 'movable_pose' in options:
            pose = np.asarray(options['movable_pose'], dtype=np.float64)
            if pose.shape != (7,):
                raise ValueError('movable_pose must have 7 values (xyz + quaternion)')
            self._task.initial_movable_pose = pose.copy()
        else:
            self._task.initial_movable_pose = np.array(
                [*self.config.movable_xyz, 1, 0, 0, 0], dtype=np.float64
            )
        self._dm_env.reset()
        self._neutral = BimanualViperXTask.get_qpos(self.physics).copy()
        self._nsteps = 0
        self._stable_steps = 0
        return self._observation(), {'stack': self.stack_status()}

    def step(self, action):
        if self._neutral is None:
            raise RuntimeError('Call reset before step')
        action = np.asarray(action, dtype=np.float32)
        if not self.action_space.contains(action):
            raise ValueError('Expected finite float32 action with 7 values in [-1, 1]')
        command = self._neutral.copy()
        i = self.offset
        command[i:i + 6] += self.config.joint_delta_limit * action[:6]
        # Use the relevant joint limits, with joint identifiers resolved by qpos address.
        base_qpos_adr = 8 if self.arm == 'right' else 0
        for j in range(6):
            matches = np.flatnonzero(self.physics.model.jnt_qposadr == base_qpos_adr + j)
            if len(matches) != 1:
                raise RuntimeError('Unexpected ALOHA joint layout')
            jid = int(matches[0])
            if self.physics.model.jnt_limited[jid]:
                lo, hi = self.physics.model.jnt_range[jid]
                command[i + j] = np.clip(command[i + j], lo, hi)
        command[i + 6] = 0.5 * (float(action[6]) + 1.0)
        self._dm_env.step(command.astype(np.float64))
        self._nsteps += 1
        status = self.stack_status()
        self._stable_steps = self._stable_steps + 1 if status['stable_now'] else 0
        required = max(1, int(np.ceil(self.config.settling_seconds / DT)))
        success = self._stable_steps >= required
        terminated = bool(success)
        truncated = bool(self._nsteps >= self.config.max_steps and not success)
        # Milestone 3: sparse reward only. Later add progress-based shaping.
        reward = float(success)
        info = {'is_success': bool(success), 'stack': status,
                'consecutive_stable_steps': self._stable_steps,
                'required_stable_steps': required}
        return self._observation(), reward, terminated, truncated, info

    def close(self):
        if hasattr(self._dm_env, 'close'):
            self._dm_env.close()
