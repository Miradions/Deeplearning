"""Two-cube ALOHA stacking environment: one active arm, state observations, staged reward.

One MuJoCo simulation holds the upstream bimanual ALOHA model, the upstream movable
red cube and a fixed blue target cube that this module adds to the scene. Upstream
Gym-ALOHA files are never modified: the scene is patched in a temporary copy.

What changed relative to milestone 3 (see README section 19 for the evidence):

* **Action interface.** Joint targets are *accumulated* across steps. The old
  interface rebuilt the command from the reset pose every step, which pinned the
  arm within 0.15 rad of home for the whole episode. Two modes share one target
  state: ``joint`` (six joint deltas) and ``ee`` (pinch-point deltas with the
  gripper held top-down by inverse kinematics inside the environment).
* **Geometry.** The table top is at z = 0, so a 4 cm cube rests with its centre at
  z = 0.02. The target cube used to sit at z = 0.05, i.e. floating 3 cm above the
  table.
* **Reward.** Staged reach/grasp/lift/align/stable reward with every term reported
  in ``info`` (``rewards.py``). ``reward_mode='sparse'`` keeps the old 0/1 reward
  for the ablation.
* **Success detector.** A stack must also be *flat*. The upstream cube has joint
  friction and an inflated inertia that let it rest tilted on one corner; the old
  detector accepted that.
"""
from __future__ import annotations

import shutil
import tempfile
import xml.etree.ElementTree as ET
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
from dm_control import mujoco
from dm_control.rl import control
from gymnasium import spaces
from gym_aloha.constants import (
    ASSETS_DIR,
    DT,
    START_ARM_POSE,
    normalize_puppet_gripper_position,
)
from gym_aloha.tasks.sim import BimanualViperXTask

from .kinematics import ArmKinematics
from .rewards import MAX_SCORE, REWARD_TERMS, SUCCESS_STAGE, RewardState, staged_reward

# Layout of the flat observation vector. The scripted expert and the tests index the
# observation through this table, never through hard-coded numbers.
OBS_LAYOUT = OrderedDict(
    arm_qpos=slice(0, 6),           # active arm joint angles [rad]
    arm_qvel=slice(6, 12),          # active arm joint velocities [rad/s]
    gripper_opening=slice(12, 13),  # normalised finger opening, 0 closed .. 1 open
    pinch_pos=slice(13, 16),        # point between the finger pads [m]
    cube_pos=slice(16, 19),         # movable cube centre [m]
    cube_quat=slice(19, 23),        # movable cube orientation (w, x, y, z), w >= 0
    cube_linvel=slice(23, 26),      # [m/s]
    cube_angvel=slice(26, 29),      # [rad/s]
    target_pos=slice(29, 32),       # fixed cube centre [m]
    pinch_to_cube=slice(32, 35),    # cube - pinch [m]
    cube_to_goal=slice(35, 38),     # stacked-centre goal - cube [m]
    contacts=slice(38, 42),         # left pad, right pad, cube-on-target, cube-on-table
    joint_lead=slice(42, 48),       # commanded minus measured joint angle [rad]
    pinch_lead=slice(48, 51),       # commanded minus measured pinch position [m]
)
OBS_DIM = 51
_OBS_BOUND = np.concatenate([
    np.full(6, 3.2), np.full(6, 10.0), [1.5], np.full(3, 2.0), np.full(3, 2.0),
    np.full(4, 1.0), np.full(3, 5.0), np.full(3, 30.0), np.full(3, 2.0),
    np.full(3, 2.0), np.full(3, 2.0), np.full(4, 1.0), np.full(6, 1.0), np.full(3, 0.5),
]).astype(np.float32)


@dataclass(frozen=True)
class StackConfig:
    # --- geometry -------------------------------------------------------------------
    # Table top is the plane z = table_z. A cube of edge 0.04 m resting on it has its
    # centre at table_z + 0.02. (Upstream spawns its cube at z = 0.05 and lets it drop.)
    cube_edge: float = 0.04
    table_z: float = 0.0
    target_xyz: tuple[float, float, float] = (0.08, 0.50, 0.02)
    movable_xyz: tuple[float, float, float] = (0.20, 0.50, 0.02)

    # --- task -----------------------------------------------------------------------
    task: str = 'stack'                 # 'stack' (curriculum stage 2) or 'lift' (stage 1)
    max_steps: int = 300                # 6 s at 50 Hz
    lift_success_height: float = 0.05   # lift task: cube centre this far above rest

    # --- success detector -----------------------------------------------------------
    xy_tolerance: float = 0.015
    z_tolerance: float = 0.009
    max_tilt_deg: float = 5.0
    max_linear_speed: float = 0.03
    max_angular_speed: float = 0.5
    release_aperture: float = 0.65
    settling_seconds: float = 0.20

    # --- action interface -----------------------------------------------------------
    action_mode: str = 'joint'          # 'joint' (7-D) or 'ee' (4-D)
    start_pose: str = 'ready'           # 'ready' (top-down, gripper open) or 'upstream'
    ready_pinch_xyz: tuple[float, float, float] = (0.14, 0.50, 0.18)
    joint_delta_limit: float = 0.05     # rad added to a joint target per step at |a| = 1
    joint_max_lead: float = 0.20        # rad a joint target may lead the measured angle
    ee_delta_limit: float = 0.01        # m added to the pinch target per step at |a| = 1
    ee_max_lead: float = 0.03           # m the pinch target may lead the measured pinch
    workspace_low: tuple[float, float, float] = (0.00, 0.32, 0.018)
    workspace_high: tuple[float, float, float] = (0.32, 0.68, 0.25)

    # --- start-state randomisation (scope ladder step 2) ----------------------------
    spawn_xy_jitter: tuple[float, float] = (0.0, 0.0)   # uniform half-ranges [m]
    spawn_yaw_jitter: float = 0.0                       # uniform half-range [rad]
    # Optional target-cube randomisation around ``target_xyz`` (zero keeps it fixed).
    target_xy_jitter: tuple[float, float] = (0.0, 0.0)  # uniform half-ranges [m]
    min_cube_separation: float = 0.10   # minimum xy centre distance between the cubes [m]

    # --- reward ---------------------------------------------------------------------
    reward_mode: str = 'shaped'         # 'shaped' or 'sparse'
    reach_scale: float = 5.0            # 1 - tanh(scale * distance); 5 still slopes at 20 cm
    align_scale: float = 5.0
    hover_clearance: float = 0.03
    hover_radius: float = 0.05
    open_weight: float = 0.2
    carry_flatness_weight: float = 0.0  # optional experiment; zero retains original reward
    carry_flatness_scale_deg: float = 20.0
    failure_penalty: float = 100.0      # cap on the cost of ending an episode by failure
    cube_bounds_margin: float = 0.08    # cube further than this outside the workspace = lost

    def validate(self) -> None:
        if self.task not in MAX_SCORE:
            raise ValueError(f"task must be one of {sorted(MAX_SCORE)}")
        if self.action_mode not in ('joint', 'ee'):
            raise ValueError("action_mode must be 'joint' or 'ee'")
        if self.start_pose not in ('ready', 'upstream'):
            raise ValueError("start_pose must be 'ready' or 'upstream'")
        if self.action_mode == 'ee' and self.start_pose != 'ready':
            raise ValueError("action_mode='ee' needs start_pose='ready' (top-down pose family)")
        if self.reward_mode not in ('shaped', 'sparse'):
            raise ValueError("reward_mode must be 'shaped' or 'sparse'")
        if self.max_steps <= 0 or self.settling_seconds <= 0:
            raise ValueError('max_steps and settling_seconds must be positive')
        if not np.isfinite(self.carry_flatness_weight) or not 0 <= self.carry_flatness_weight <= 1:
            raise ValueError('carry_flatness_weight must be finite and in [0, 1]')
        if not np.isfinite(self.carry_flatness_scale_deg) or self.carry_flatness_scale_deg <= 0:
            raise ValueError('carry_flatness_scale_deg must be finite and positive')
        if len(self.target_xy_jitter) != 2 or min(self.target_xy_jitter) < 0:
            raise ValueError('target_xy_jitter must be two nonnegative half-ranges')
        if not self.min_cube_separation >= self.cube_edge * 1.5:
            raise ValueError('min_cube_separation must keep the cubes clearly apart')


def sample_start(cfg: StackConfig, rng) -> np.ndarray:
    """Sample a start: movable pose (xyz + quaternion) followed by target x, y.

    Movable position/yaw and target position are drawn uniformly from their
    half-ranges; draws closer than ``min_cube_separation`` are rejected. With zero
    target jitter the target stays at ``target_xyz`` and no rejection can occur
    unless the movable range itself reaches the target.
    """
    jx, jy = cfg.spawn_xy_jitter
    tx, ty = cfg.target_xy_jitter
    for _ in range(10000):
        x = cfg.movable_xyz[0] + (rng.uniform(-jx, jx) if jx > 0 else 0.0)
        y = cfg.movable_xyz[1] + (rng.uniform(-jy, jy) if jy > 0 else 0.0)
        yaw = rng.uniform(-cfg.spawn_yaw_jitter, cfg.spawn_yaw_jitter) if cfg.spawn_yaw_jitter > 0 else 0.0
        gx = cfg.target_xyz[0] + (rng.uniform(-tx, tx) if tx > 0 else 0.0)
        gy = cfg.target_xyz[1] + (rng.uniform(-ty, ty) if ty > 0 else 0.0)
        if np.hypot(x - gx, y - gy) >= cfg.min_cube_separation:
            return np.array([x, y, cfg.movable_xyz[2], np.cos(yaw / 2), 0.0, 0.0,
                             np.sin(yaw / 2), gx, gy], dtype=np.float64)
    raise ValueError('Could not sample cube positions satisfying min_cube_separation')


def split_start(cfg: StackConfig, start) -> tuple[np.ndarray, np.ndarray]:
    """Return (movable 7-pose, target xyz) from a 7- or 9-value start."""
    start = np.asarray(start, dtype=np.float64)
    if start.shape == (7,):
        return start.copy(), np.array(cfg.target_xyz, dtype=np.float64)
    if start.shape == (9,):
        return start[:7].copy(), np.array([start[7], start[8], cfg.target_xyz[2]], dtype=np.float64)
    raise ValueError('A start pose must have 7 values (xyz + quaternion) or 9 (+ target x, y)')


class StackingTask(BimanualViperXTask):
    """Uses the upstream 14-D -> 16-actuator mapping without upstream transfer rewards."""

    def __init__(self, config: StackConfig):
        super().__init__()
        self.config = config
        self.initial_movable_pose = np.array(
            [*config.movable_xyz, 1.0, 0.0, 0.0, 0.0], dtype=np.float64
        )
        self.initial_target_xyz = np.array(config.target_xyz, dtype=np.float64)
        # Raw 16-value qpos (6 joints + 2 finger slides per arm); StackingEnv overwrites
        # the active arm with its ready pose when start_pose == 'ready'.
        self.initial_arm_qpos = np.array(START_ARM_POSE, dtype=np.float64)

    def initialize_episode(self, physics):
        # Updating the named free joint does not assume fixed qpos[16:] offsets.
        joint_id = physics.model.name2id('red_box_joint', 'joint')
        qadr = int(physics.model.jnt_qposadr[joint_id])
        target_body = physics.model.name2id('stack_target', 'body')
        with physics.reset_context():
            # The target cube is a static body; its position is a model parameter.
            physics.model.body_pos[target_body] = self.initial_target_xyz
            physics.data.qpos[:16] = self.initial_arm_qpos
            physics.data.ctrl[:] = self.initial_arm_qpos
            physics.data.qpos[qadr:qadr + 7] = self.initial_movable_pose
            physics.data.qvel[:] = 0
        super().initialize_episode(physics)

    def get_observation(self, physics):
        # StackingEnv builds its own observation. The upstream method renders three
        # 640x480 cameras on every step, which is what made the stock task slow.
        return OrderedDict()

    @staticmethod
    def get_env_state(physics):
        jid = physics.model.name2id('red_box_joint', 'joint')
        i = int(physics.model.jnt_qposadr[jid])
        return np.asarray(physics.data.qpos[i:i + 7]).copy()

    def get_reward(self, physics):
        # The dm_control environment expects a task reward; the Gymnasium wrapper
        # computes the actual stacking reward.
        return 0.0


class StackingEnv(gym.Env):
    """Single active arm, two cubes, low-dimensional state and success logic.

    Actions (all in [-1, 1]; the last entry is always the gripper, -1 closed, +1 open):

    * ``action_mode='joint'``: 6 joint-target increments + gripper (7 values).
    * ``action_mode='ee'``: pinch-point target increments dx, dy, dz + gripper
      (4 values). The environment solves the inverse kinematics and keeps the
      gripper pointing straight down.

    In both modes the increments are added to a persistent target, clipped to joint
    limits (``ee``: to the workspace box) and kept within a bounded lead of the
    measured state so the position actuators cannot wind up against an obstacle.

    Observation: 51 float32 values, see ``OBS_LAYOUT``.

    ``info`` always contains ``is_success``, ``stage``, ``reward_terms`` (the five
    shaping terms) and ``stack`` (raw detector quantities). The final step of an
    episode also carries flat ``ep_*`` summaries for logging.
    """
    metadata = {'render_modes': ['rgb_array'], 'render_fps': int(round(1 / DT))}

    def __init__(self, arm='right', config: StackConfig | None = None, render_mode=None,
                 camera='stack_view', render_size=(480, 640)):
        super().__init__()
        if arm not in ('left', 'right'):
            raise ValueError('arm must be left or right')
        if render_mode not in (None, 'rgb_array'):
            raise ValueError("render_mode must be None or 'rgb_array'")
        self.arm = arm
        self.config = config or StackConfig()
        self.config.validate()
        self.render_mode = render_mode
        self._camera = camera
        self._render_size = tuple(render_size)
        self.offset = 7 if arm == 'right' else 0          # index into the 14-D action
        self._raw_offset = 8 if arm == 'right' else 0     # index into the 16-value qpos

        physics = self._build_physics()
        task = StackingTask(self.config)
        self._dm_env = control.Environment(
            physics, task, time_limit=float('inf'),
            control_timestep=DT, n_sub_steps=None, flat_observation=False,
        )
        self.physics = physics
        self._task = task
        self._model = physics.model.ptr     # raw mujoco structs for direct API calls
        self._data = physics.data.ptr
        self.kin = ArmKinematics(self._model, arm)

        model = physics.model
        self._move_geom = model.name2id('red_box', 'geom')
        self._target_geom = model.name2id('stack_target_geom', 'geom')
        self._table_geom = model.name2id('table', 'geom')
        self._moving_body = int(model.geom_bodyid[self._move_geom])
        self._target_body = int(model.geom_bodyid[self._target_geom])
        self._free_joint_id = model.name2id('red_box_joint', 'joint')
        self._free_qpos_adr = int(model.jnt_qposadr[self._free_joint_id])
        self._free_dof_adr = int(model.jnt_dofadr[self._free_joint_id])
        geom_names = [model.id2name(i, 'geom') or '' for i in range(model.ngeom)]
        self._left_pad_geom = geom_names.index(f'vx300s_{arm}/10_left_gripper_finger')
        self._right_pad_geom = geom_names.index(f'vx300s_{arm}/10_right_gripper_finger')
        # Any part of either robot touching the cube means "not released".
        self._is_robot_geom = np.array([n.startswith('vx300s_') for n in geom_names])

        self._rest_z = self.config.table_z + self.config.cube_edge / 2.0
        self._ws_low = np.array(self.config.workspace_low, dtype=np.float64)
        self._ws_high = np.array(self.config.workspace_high, dtype=np.float64)
        self._required_stable = max(1, int(np.ceil(self.config.settling_seconds / DT)))

        if self.config.start_pose == 'ready':
            # Elbow-up seed; the solver stays on that branch.
            seed = np.array([0.0, -0.3, 0.4, 0.0, 0.0, 0.0])
            ready_q, _, err = self.kin.solve_top_down(
                np.array(self.config.ready_pinch_xyz), seed)
            if err > 1e-4:
                raise ValueError(
                    f'ready_pinch_xyz {self.config.ready_pinch_xyz} is not reachable '
                    f'top-down (residual {err:.4f} m)')
            raw = np.array(START_ARM_POSE, dtype=np.float64)
            raw[self._raw_offset:self._raw_offset + 6] = ready_q
            open_finger = float(model.jnt_range[
                model.name2id(f'vx300s_{arm}/left_finger', 'joint'), 1])
            raw[self._raw_offset + 6] = open_finger
            raw[self._raw_offset + 7] = -open_finger
            task.initial_arm_qpos = raw

        self._hold = None            # 14-D command that keeps both arms where they reset
        self._target_q = None        # persistent joint targets of the active arm (6,)
        self._pinch_target = None    # pinch position those joint targets correspond to
        self._nsteps = 0
        self._stable_steps = 0
        self._needs_reset = True
        self._episode = {}
        n_act = 7 if self.config.action_mode == 'joint' else 4
        self.action_space = spaces.Box(-1.0, 1.0, shape=(n_act,), dtype=np.float32)
        self.observation_space = spaces.Box(-_OBS_BOUND, _OBS_BOUND, dtype=np.float32)

    # ------------------------------------------------------------------ construction
    def _build_physics(self):
        """Compile the upstream transfer-cube scene plus a fixed target cube."""
        assets_dir = Path(ASSETS_DIR).resolve()
        with tempfile.TemporaryDirectory(prefix='aloha_stack_') as tmp:
            temp_dir = Path(tmp)
            # Copy upstream assets because Windows may not allow symlink creation.
            # The scene XML is the only file we modify.
            for asset in assets_dir.iterdir():
                if asset.name == 'scene.xml':
                    continue
                destination = temp_dir / asset.name
                if asset.is_dir():
                    shutil.copytree(asset, destination)
                else:
                    shutil.copy2(asset, destination)

            tree = ET.parse(assets_dir / 'scene.xml')
            worldbody = tree.getroot().find('worldbody')
            if worldbody is None:
                raise RuntimeError('Upstream scene.xml has no <worldbody> element')

            target = ET.SubElement(worldbody, 'body', {
                'name': 'stack_target',
                'pos': ' '.join(map(str, self.config.target_xyz)),
            })
            h = self.config.cube_edge / 2.0
            ET.SubElement(target, 'geom', {
                'name': 'stack_target_geom', 'type': 'box', 'size': f'{h} {h} {h}',
                'rgba': '0.15 0.35 0.95 1', 'friction': '1 0.005 0.0001', 'condim': '4',
            })
            # A close side-on camera on the work area, used only by render().
            focus = ET.SubElement(worldbody, 'body', {
                'name': 'stack_view_focus', 'pos': '0.15 0.5 0.09'})
            ET.SubElement(focus, 'site', {
                'name': 'stack_view_focus', 'size': '0.001', 'rgba': '0 0 0 0'})
            ET.SubElement(worldbody, 'light', {
                'name': 'stack_view_light', 'pos': '0.15 0.2 0.6', 'dir': '0 0.45 -0.9',
                'diffuse': '0.5 0.5 0.5', 'specular': '0.1 0.1 0.1', 'castshadow': 'false'})
            ET.SubElement(worldbody, 'camera', {
                'name': 'stack_view', 'pos': '0.02 0.08 0.24', 'fovy': '42',
                'mode': 'targetbody', 'target': 'stack_view_focus',
            })
            tree.write(temp_dir / 'scene.xml', encoding='unicode', xml_declaration=True)
            entry = temp_dir / 'bimanual_viperx_transfer_cube.xml'
            model_tree = ET.parse(entry)
            self._customize_model(model_tree)
            model_tree.write(entry, encoding='unicode', xml_declaration=True)
            # MuJoCo resolves the original XML includes and mesh assets.
            return mujoco.Physics.from_xml_path(
                str(entry))

    def _customize_model(self, tree):
        """Optional evaluation-scene extension; ordinary two-cube models are unchanged."""

    # ----------------------------------------------------------------- state queries
    def _cube_xyz(self):
        return np.asarray(self.physics.data.xpos[self._moving_body]).copy()

    def _target_xyz(self):
        return np.asarray(self.physics.data.xpos[self._target_body]).copy()

    def _goal_xyz(self):
        """Centre of the movable cube when it is correctly stacked."""
        return self._target_xyz() + np.array([0.0, 0.0, self.config.cube_edge])

    def _gripper_opening(self) -> float:
        finger = float(self._data.qpos[self.kin.finger_qpos_adr[0]])
        return float(normalize_puppet_gripper_position(finger))

    def _gripper_open(self) -> bool:
        return self._gripper_opening() >= self.config.release_aperture

    def _scan_contacts(self) -> dict:
        """One pass over the contact list; every contact-based flag comes from here."""
        flags = {'left_pad': False, 'right_pad': False, 'target': False,
                 'table': False, 'robot': False}
        ncon = int(self._data.ncon)
        if ncon == 0:
            return flags
        pairs = np.asarray(self._data.contact.geom[:ncon])
        involved = (pairs == self._move_geom).any(axis=1)
        if not involved.any():
            return flags
        pairs = pairs[involved]
        others = np.where(pairs[:, 0] == self._move_geom, pairs[:, 1], pairs[:, 0])
        flags['left_pad'] = bool((others == self._left_pad_geom).any())
        flags['right_pad'] = bool((others == self._right_pad_geom).any())
        flags['target'] = bool((others == self._target_geom).any())
        flags['table'] = bool((others == self._table_geom).any())
        flags['robot'] = bool(self._is_robot_geom[others].any())
        return flags

    def _support_contact(self) -> bool:
        return self._scan_contacts()['target']

    def _cube_gripper_contact(self) -> bool:
        return self._scan_contacts()['robot']

    def _cube_tilt_deg(self) -> float:
        """Angle between the vertical and the nearest cube face normal."""
        rot = self._data.xmat[self._moving_body].reshape(3, 3)
        return float(np.degrees(np.arccos(np.clip(np.abs(rot[2]).max(), -1.0, 1.0))))

    def _grasped(self, contacts: dict) -> bool:
        """The cube sits between the finger pads and is held by them.

        Normally that means both pads touch it. While the arm accelerates, one pad
        contact can drop out of MuJoCo's contact list for a single step even though
        the cube stays in the hand; a cube that is off the table, off the target and
        still touching one pad is therefore also counted as held. Without this the
        reward would dip by two stages for one step in the middle of a clean carry.
        """
        both = contacts['left_pad'] and contacts['right_pad']
        one = contacts['left_pad'] or contacts['right_pad']
        airborne = not contacts['table'] and not contacts['target']
        if not (both or (one and airborne)):
            return False
        rot = self._data.xmat[self.kin.gripper_body].reshape(3, 3)
        local = rot.T @ (self._cube_xyz() - self._data.xpos[self.kin.gripper_body])
        return bool(0.08 <= local[0] <= 0.18 and abs(local[1]) <= 0.02 and abs(local[2]) <= 0.03)

    def stack_status(self, contacts: dict | None = None) -> dict:
        contacts = contacts or self._scan_contacts()
        move, goal = self._cube_xyz(), self._goal_xyz()
        vel = np.asarray(self._data.qvel[self._free_dof_adr:self._free_dof_adr + 6])
        xy_error = float(np.linalg.norm(move[:2] - goal[:2]))
        z_error = float(abs(move[2] - goal[2]))
        tilt = self._cube_tilt_deg()
        supported = contacts['target']
        gripper_open = self._gripper_open()
        robot_contact = bool(contacts['robot'])
        released = gripper_open and not robot_contact
        linear_speed = float(np.linalg.norm(vel[:3]))
        angular_speed = float(np.linalg.norm(vel[3:]))
        stable_now = bool(
            supported and released
            and xy_error <= self.config.xy_tolerance
            and z_error <= self.config.z_tolerance
            and tilt <= self.config.max_tilt_deg
            and linear_speed <= self.config.max_linear_speed
            and angular_speed <= self.config.max_angular_speed
        )
        return {
            'supported': supported, 'released': released,
            'gripper_open': gripper_open, 'robot_contact': robot_contact,
            'xy_error': xy_error, 'z_error': z_error, 'tilt_deg': tilt,
            'linear_speed': linear_speed, 'angular_speed': angular_speed,
            'stable_now': stable_now,
        }

    def _observation(self, contacts: dict | None = None):
        contacts = contacts or self._scan_contacts()
        d = self._data
        q = self.kin.joint_positions(d)
        pinch = self.kin.pinch_position(d)
        cube = self._cube_xyz()
        quat = np.array(d.qpos[self._free_qpos_adr + 3:self._free_qpos_adr + 7])
        if quat[0] < 0:
            quat = -quat
        cube_vel = np.array(d.qvel[self._free_dof_adr:self._free_dof_adr + 6])
        obs = np.concatenate([
            q, self.kin.joint_velocities(d), [self._gripper_opening()],
            pinch, cube, quat, cube_vel[:3], cube_vel[3:], self._target_xyz(),
            cube - pinch, self._goal_xyz() - cube,
            [float(contacts['left_pad']), float(contacts['right_pad']),
             float(contacts['target']), float(contacts['table'])],
            self._target_q - q, self._pinch_target - pinch,
        ])
        obs = np.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)
        return np.clip(obs, -_OBS_BOUND, _OBS_BOUND).astype(np.float32)

    # --------------------------------------------------------------------- episode
    def _sample_movable_pose(self) -> np.ndarray:
        cfg = self.config
        if any(cfg.target_xy_jitter):
            return sample_start(cfg, self.np_random)
        jx, jy = cfg.spawn_xy_jitter
        x = cfg.movable_xyz[0] + self.np_random.uniform(-jx, jx) if jx > 0 else cfg.movable_xyz[0]
        y = cfg.movable_xyz[1] + self.np_random.uniform(-jy, jy) if jy > 0 else cfg.movable_xyz[1]
        yaw = (self.np_random.uniform(-cfg.spawn_yaw_jitter, cfg.spawn_yaw_jitter)
               if cfg.spawn_yaw_jitter > 0 else 0.0)
        return np.array([x, y, cfg.movable_xyz[2],
                         np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)], dtype=np.float64)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options and 'movable_pose' in options:
            start = np.asarray(options['movable_pose'], dtype=np.float64)
            if start.shape not in ((7,), (9,)):
                raise ValueError('movable_pose must have 7 values (xyz + quaternion) or 9 (+ target x, y)')
        else:
            start = self._sample_movable_pose()
        pose, target = split_start(self.config, start)
        self._task.initial_movable_pose = pose.copy()
        self._task.initial_target_xyz = target
        self._dm_env.reset()
        self._hold = BimanualViperXTask.get_qpos(self.physics).copy()
        self._target_q = self.kin.joint_positions(self._data)
        self._pinch_target = self.kin.pinch_position(self._data).copy()
        self._nsteps = 0
        self._stable_steps = 0
        self._needs_reset = False
        self._episode = {'return': 0.0, 'max_stage': 0,
                         **{term: 0.0 for term in REWARD_TERMS}}
        contacts = self._scan_contacts()
        return self._observation(contacts), {'stack': self.stack_status(contacts)}

    def _advance_targets(self, action: np.ndarray) -> None:
        """Fold one action into the persistent joint targets of the active arm."""
        cfg = self.config
        q = self.kin.joint_positions(self._data)
        if cfg.action_mode == 'joint':
            target = self._target_q + cfg.joint_delta_limit * action[:6].astype(np.float64)
            # Anti-windup: a target may lead the joint by a bounded angle only.
            target = np.clip(target, q - cfg.joint_max_lead, q + cfg.joint_max_lead)
            self._target_q = np.clip(target, self.kin.lower, self.kin.upper)
            self._pinch_target = self.kin.forward(self._target_q)[0]
            return
        pinch = self.kin.pinch_position(self._data)
        goal = self._pinch_target + cfg.ee_delta_limit * action[:3].astype(np.float64)
        goal = np.clip(goal, self._ws_low, self._ws_high)
        lead = goal - pinch
        distance = float(np.sqrt(lead @ lead))
        if distance > cfg.ee_max_lead:
            goal = pinch + lead * (cfg.ee_max_lead / distance)
        # One Gauss-Newton step per control step (see ArmKinematics.top_down_step).
        # The lead clamp above keeps the stored target next to the arm even when
        # the goal is pushed against a joint limit.
        self._target_q = self.kin.top_down_step(goal, self._target_q)
        self._pinch_target = goal

    def step(self, action):
        if self._needs_reset:
            raise RuntimeError('Call reset before step')
        action = np.asarray(action, dtype=np.float32)
        if action.shape != self.action_space.shape or not np.all(np.isfinite(action)):
            raise ValueError(
                f'Expected a finite action of shape {self.action_space.shape}, got {action!r}')
        action = np.clip(action, -1.0, 1.0)

        self._advance_targets(action)
        command = self._hold.copy()
        i = self.offset
        command[i:i + 6] = self._target_q
        command[i + 6] = 0.5 * (float(action[-1]) + 1.0)   # normalised gripper opening

        physics_error = False
        try:
            self._dm_env.step(command.astype(np.float64))
        except control.PhysicsError:
            physics_error = True
        self._nsteps += 1

        cfg = self.config
        contacts = self._scan_contacts()
        status = self.stack_status(contacts)
        cube = self._cube_xyz()
        grasped = self._grasped(contacts)
        height = float(cube[2] - self._rest_z)

        if cfg.task == 'stack':
            holding = status['stable_now']
        else:
            holding = bool(grasped and height >= cfg.lift_success_height
                           and not contacts['table'] and not contacts['target'])
        self._stable_steps = self._stable_steps + 1 if holding else 0
        success = self._stable_steps >= self._required_stable and not physics_error

        margin = cfg.cube_bounds_margin
        cube_lost = bool(
            cube[2] < cfg.table_z - 0.05
            or np.any(cube[:2] < self._ws_low[:2] - margin)
            or np.any(cube[:2] > self._ws_high[:2] + margin)
        )
        failed = (cube_lost or physics_error) and not success

        goal = self._goal_xyz()
        terms, stage, score = staged_reward(
            cfg.task,
            RewardState(
                pinch_to_cube=float(np.linalg.norm(cube - self.kin.pinch_position(self._data))),
                opening=float(np.clip(self._gripper_opening(), 0.0, 1.0)),
                grasped=grasped, height=height, xy_error=status['xy_error'],
                z_above_goal=float(cube[2] - goal[2]),
                on_target=bool(status['supported']
                               and status['xy_error'] <= cfg.xy_tolerance),
                released=status['released'],
                flat=status['tilt_deg'] <= cfg.max_tilt_deg,
                success=bool(success),
                tilt_deg=status['tilt_deg'],
            ),
            cube_edge=cfg.cube_edge, lift_success_height=cfg.lift_success_height,
            xy_tolerance=cfg.xy_tolerance, release_aperture=cfg.release_aperture,
            reach_scale=cfg.reach_scale, align_scale=cfg.align_scale,
            hover_clearance=cfg.hover_clearance, hover_radius=cfg.hover_radius,
            open_weight=cfg.open_weight,
            carry_flatness_weight=cfg.carry_flatness_weight,
            carry_flatness_scale_deg=cfg.carry_flatness_scale_deg,
        )
        if cfg.reward_mode == 'sparse':
            reward = float(success)
        elif failed:
            # Ending the episode early must not be cheaper than playing it out badly.
            reward = -float(min(cfg.max_steps - self._nsteps + 1, cfg.failure_penalty))
        else:
            reward = score / MAX_SCORE[cfg.task] - 1.0

        terminated = bool(success or failed)
        truncated = bool(self._nsteps >= cfg.max_steps and not terminated)

        self._episode['return'] += reward
        self._episode['max_stage'] = max(self._episode['max_stage'], stage)
        for term in REWARD_TERMS:
            self._episode[term] += terms[term]

        info = {
            'is_success': bool(success), 'stack': status, 'stage': stage,
            'reward_terms': terms, 'score': float(score), 'grasped': grasped,
            'cube_height': height,
            'consecutive_stable_steps': self._stable_steps,
            'required_stable_steps': self._required_stable,
        }
        if failed:
            info['failure'] = 'physics_error' if physics_error else 'cube_out_of_reach'
        if terminated or truncated:
            self._needs_reset = True
            info['ep_max_stage'] = int(self._episode['max_stage'])
            info['ep_steps'] = int(self._nsteps)
            info['ep_final_xy_error'] = status['xy_error']
            for term in REWARD_TERMS:
                info[f'ep_mean_{term}'] = self._episode[term] / self._nsteps
        return self._observation(contacts), float(reward), terminated, truncated, info

    def render(self):
        if self.render_mode != 'rgb_array':
            return None
        height, width = self._render_size
        return self.physics.render(height=height, width=width, camera_id=self._camera)

    def close(self):
        if hasattr(self._dm_env, 'close'):
            self._dm_env.close()

    @property
    def success_stage(self) -> int:
        return SUCCESS_STAGE[self.config.task]
