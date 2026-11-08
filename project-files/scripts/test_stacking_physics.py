"""Physics-only regression test for a two-cube MuJoCo stacking scene.

No rendering, gripper, or RL is involved. Run from the VSC project root:
    python project-files/scripts/test_stacking_physics.py
"""
from pathlib import Path
import sys

import mujoco
import numpy as np

SCENE = Path(__file__).resolve().parents[1] / 'assets' / 'stacking_physics.xml'
CUBE_EDGE = 0.04


def has_contact(model, data, first, second):
    """Check a collision contact between two named geoms (either ordering)."""
    a = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, first)
    b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, second)
    if a < 0 or b < 0:
        raise ValueError(f'Missing geom: {first} or {second}')
    return any({int(c.geom1), int(c.geom2)} == {a, b}
               for c in data.contact[:data.ncon])


def is_stable_stack(model, data):
    """Heuristic: support contact, alignment, correct height, low speed.

    This test assumes a fixed target cube and an unactuated movable cube.
    A robot-integrated version must additionally require released grippers.
    """
    top = data.body('movable_block').xpos
    base = data.body('target_block').xpos
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'movable_freejoint')
    vadr = model.jnt_dofadr[joint_id]
    speed = np.linalg.norm(data.qvel[vadr:vadr + 6])
    xy_error = np.linalg.norm(top[:2] - base[:2])
    height_error = abs((top[2] - base[2]) - CUBE_EDGE)
    supported = has_contact(model, data, 'movable_geom', 'target_geom')
    return bool(supported and xy_error < 0.015 and height_error < 0.008
                and speed < 0.03)


def run_case(name, placement_xy, expect_stack):
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    # Freejoint qpos is [x, y, z, qw, qx, qy, qz].
    jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'movable_freejoint')
    adr = model.jnt_qposadr[jnt_id]
    data.qpos[adr:adr + 7] = [*placement_xy, 0.15, 1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(model, data)
    consecutive_stable_steps = 0
    max_consecutive_stable_steps = 0
    for _ in range(1500):  # 3 s of physics at 2 ms per step
        mujoco.mj_step(model, data)
        if is_stable_stack(model, data):
            consecutive_stable_steps += 1
            max_consecutive_stable_steps = max(max_consecutive_stable_steps,
                                               consecutive_stable_steps)
        else:
            consecutive_stable_steps = 0
    # 100 continuous stable steps = 0.2 s settling interval.
    passed = (max_consecutive_stable_steps >= 100) == expect_stack
    print(f'{name}: {"PASS" if passed else "FAIL"}; '
          f'max stable steps={max_consecutive_stable_steps}, '
          f'final position={np.round(data.body("movable_block").xpos, 4)}')
    return passed


def main():
    assert SCENE.is_file(), f'Missing MuJoCo XML: {SCENE}'
    # Positive: release just above stationary cube; gravity should stack it.
    good = run_case('aligned release above target', (-0.10, 0.0), True)
    # Negative: release on table far from the target; cannot count as stacking.
    bad = run_case('release away from target', (0.10, 0.0), False)
    if not (good and bad):
        sys.exit(1)
    print('Physics-only stacking tests passed (robot integration NOT tested).')


if __name__ == '__main__':
    main()
