"""How far off-centre can the cube be if the hand just descends at the nominal spot and closes?

Moves the commanded pinch straight down from the ready pose (above the nominal cube
position), closes for 8 steps, lifts 6 cm, then reports grasp, tilt and lateral offset.
"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(r'c:\Deeplearning')
sys.path.insert(0, str(ROOT / 'project-files'))
from agents.common import load_config, make_env_fn, make_stack_config  # noqa
from environments.stacking_env import OBS_LAYOUT  # noqa

cfg = make_stack_config(load_config(ROOT / 'results/imitation-62740395-audit-62740635/seed0/config.yaml')['env'])
env = make_env_fn(cfg)()


def goto(obs, waypoint, speed=1.0):
    commanded = obs[OBS_LAYOUT['pinch_pos']] + obs[OBS_LAYOUT['pinch_lead']]
    d = (np.asarray(waypoint) - commanded) / cfg.ee_delta_limit
    m = np.max(np.abs(d))
    return d * (speed / m) if m > speed else d


def trial(dx, dy):
    pose = [0.20 + dx, 0.50 + dy, 0.02, 1, 0, 0, 0]
    obs, _ = env.reset(options={'movable_pose': pose})
    nominal = np.array([0.20, 0.50])
    cube_z = obs[OBS_LAYOUT['cube_pos']][2]
    info = {}
    for _ in range(40):       # descend at nominal xy, gripper open
        a = goto(obs, [*nominal, cube_z])
        obs, _, term, trunc, info = env.step(np.r_[a, 1.0].astype(np.float32))
    for _ in range(8):         # close in place
        obs, _, term, trunc, info = env.step(np.array([0, 0, 0, -1], np.float32))
    for _ in range(25):        # lift
        a = goto(obs, [*nominal, cube_z + 0.06])
        obs, _, term, trunc, info = env.step(np.r_[a, -1.0].astype(np.float32))
    rel = obs[OBS_LAYOUT['pinch_to_cube']]
    return bool(info['grasped']), info['cube_height'], info['stack']['tilt_deg'], rel


print('Y offset (closing axis), X = 0')
for dy in [0, .005, .01, .0125, .015, .0175, .02, .025, .03, .035, .04]:
    g, h, t, rel = trial(0, dy)
    print(f'  dy={dy*100:4.1f} cm  grasped={g!s:5} height={h*100:5.2f} cm  tilt={t:5.1f} deg  cube-pinch y after={rel[1]*1000:6.1f} mm')
print('X offset (along fingers), Y = 0')
for dx in [0, .01, .02, .03, .04]:
    g, h, t, rel = trial(dx, 0)
    print(f'  dx={dx*100:4.1f} cm  grasped={g!s:5} height={h*100:5.2f} cm  tilt={t:5.1f} deg  cube-pinch x after={rel[0]*1000:6.1f} mm')
env.close()
