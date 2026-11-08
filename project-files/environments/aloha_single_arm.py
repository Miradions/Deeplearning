"""Single-arm control and privileged-state probe for the upstream ALOHA transfer task.

This is an integration/probing wrapper, NOT the final block-stacking environment.
The seven actions are six normalized DELTAS around the reset joint pose and
one normalized gripper aperture target (0=closed, 1=open).
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gym_aloha.tasks.sim import BimanualViperXTask


class SingleArmAlohaProbe(gym.Env):
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, arm: str = "right", joint_delta_limit: float = 0.15):
        super().__init__()
        if arm not in ("left", "right"):
            raise ValueError("arm must be 'left' or 'right'")
        if joint_delta_limit <= 0:
            raise ValueError("joint_delta_limit must be > 0")
        self.arm = arm
        self.offset = 0 if arm == "left" else 7
        self.joint_delta_limit = float(joint_delta_limit)
        # Smaller pixels reduce rendering cost; upstream task also renders its own images.
        self.env = gym.make(
            "gym_aloha/AlohaTransferCube-v0",
            obs_type="pixels",
            observation_width=64,
            observation_height=64,
        )
        self.action_space = spaces.Box(-1.0, 1.0, shape=(7,), dtype=np.float32)
        # Both arms' 14 generalized positions + 14 velocities + cube XYZ = 31.
        self.observation_space = spaces.Box(
            -np.inf, np.inf, shape=(31,), dtype=np.float32
        )
        self._neutral = None

    @property
    def physics(self):
        return self.env.unwrapped._env.physics

    def _cube_position(self):
        """Get cube XYZ from transfer-task free-joint qpos, not its geom name.

        Upstream TransferCubeTask.get_env_state returns qpos[16:]; the
        single cube's free joint stores [x, y, z, qw, qx, qy, qz].
        This depends on the upstream task layout and is NOT a generic
        MuJoCo lookup for arbitrary stacking scenes.
        """
        cube_state = np.asarray(self.physics.data.qpos[16:], dtype=np.float64)
        if cube_state.shape != (7,):
            raise RuntimeError(
                f"Expected upstream transfer-cube free joint with 7 qpos "
                f"values after the robot's first 16; found {cube_state.shape}. "
                "Inspect physics.model joints and their qpos addresses."
            )
        return cube_state[:3].astype(np.float32, copy=True)

    def _observation(self):
        qpos = BimanualViperXTask.get_qpos(self.physics)
        qvel = BimanualViperXTask.get_qvel(self.physics)
        return np.concatenate((qpos, qvel, self._cube_position())).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.env.reset(seed=seed)
        self._neutral = BimanualViperXTask.get_qpos(self.physics).copy()
        return self._observation(), {"arm": self.arm, "upstream_task": "transfer_cube"}

    def step(self, action):
        if self._neutral is None:
            raise RuntimeError("Call reset() before step()")
        action = np.asarray(action, dtype=np.float32)
        if not self.action_space.contains(action):
            raise ValueError("Action must be a finite 7-vector in [-1, 1]")
        full = self._neutral.copy()
        i = self.offset
        # Convert normalized signed DELTAS to absolute joint targets.
        full[i:i + 6] = self._neutral[i:i + 6] + self.joint_delta_limit * action[:6]
        # Match joint limits by qpos address rather than guessing joint names.
        # The upstream robot has 8 qpos entries per arm (6 joints + 2 fingers).
        model = self.physics.model
        arm_qpos_offset = 0 if self.arm == "left" else 8
        for k in range(6):
            qpos_address = arm_qpos_offset + k
            matches = np.flatnonzero(model.jnt_qposadr == qpos_address)
            if len(matches) != 1:
                raise RuntimeError(
                    f"Expected exactly one joint at qpos address {qpos_address}, "
                    f"found {len(matches)}"
                )
            jid = int(matches[0])
            if model.jnt_limited[jid]:
                low, high = model.jnt_range[jid]
                full[i + k] = np.clip(full[i + k], low, high)
        full[i + 6] = (float(action[6]) + 1.0) / 2.0
        _, reward, terminated, truncated, info = self.env.step(full.astype(np.float64))
        info = dict(info)
        info["upstream_transfer_reward"] = float(reward)
        # This reward and termination are upstream CUBE TRANSFER, not stacking.
        return self._observation(), float(reward), terminated, truncated, info

    def close(self):
        self.env.close()
