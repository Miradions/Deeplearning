"""Compare scripted expert and BC student behaviour around close/lift/carry on the same 50 poses."""
import csv, collections, json, statistics as st, sys
from pathlib import Path
import numpy as np

ROOT = Path(r'c:\Deeplearning')
sys.path.insert(0, str(ROOT / 'project-files'))
from agents.common import load_config, load_eval_set, make_env_fn, make_stack_config  # noqa
from environments.scripted_policy import ScriptedStackPolicy  # noqa
from environments.stacking_env import OBS_LAYOUT  # noqa

audit = ROOT / 'results/imitation-62740395-audit-62740635'
cfg = make_stack_config(load_config(audit / 'seed0/config.yaml')['env'])
poses = load_eval_set(audit / 'seed0/eval_set.json')['poses']


def metrics(rows):
    """rows: dicts with grip, az, ax, ay, grasped, height, lin, ang, rel_z, left, right, opening, tilt."""
    cc = next((i for i, r in enumerate(rows) if r['grip'] < 0), None)
    if cc is None:
        return None
    up = next((i for i in range(cc, len(rows)) if rows[i]['az'] > .3), None)
    lift = next((i for i, r in enumerate(rows) if r['height'] > .01), None)
    out = dict(close_to_up=(up - cc) if up is not None else None,
               pads_at_up=(rows[up]['left'] and rows[up]['right']) if up is not None else None,
               open_at_up=rows[up]['opening'] if up is not None else None)
    if lift is None:
        return out
    held = []
    for i in range(lift, len(rows)):
        if not rows[i]['grasped'] or rows[i]['height'] < .005:
            break
        held.append(i)
    out['held_steps'] = len(held)
    if held:
        h = [rows[i] for i in held]
        out['max_lin'] = max(r['lin'] for r in h)
        out['max_ang'] = max(r['ang'] for r in h)
        out['max_tilt'] = max(r['tilt'] for r in h)
        out['max_cmd_xy'] = max(max(abs(r['ax']), abs(r['ay'])) for r in h)
        out['mean_cmd_xy'] = float(np.mean([np.hypot(r['ax'], r['ay']) for r in h]))
        # direction reversals of the commanded xy motion while held (jerkiness)
        rev = sum(1 for a, b in zip(h, h[1:]) if a['ax'] * b['ax'] < -1e-4 and abs(a['ax']) > .05 and abs(b['ax']) > .05)
        out['x_reversals'] = rev
        z0 = h[0]['rel_z']
        out['slip_z_mm'] = 1000 * max(abs(r['rel_z'] - z0) for r in h)
        out['one_pad_frac'] = float(np.mean([not (r['left'] and r['right']) for r in h]))
    return out


def expert_rows():
    env = make_env_fn(cfg)()
    episodes = []
    expert = ScriptedStackPolicy(cfg)
    for pose in poses:
        obs, _ = env.reset(options={'movable_pose': pose})
        expert.reset()
        rows, done = [], False
        while not done:
            phase = expert.phase
            a = expert.act(obs)
            obs, _, term, trunc, info = env.step(a)
            done = term or trunc
            c = obs[OBS_LAYOUT['contacts']] > .5
            q = obs[OBS_LAYOUT['cube_quat']]
            tilt = float(np.degrees(2 * np.arccos(np.clip(np.sqrt(q[0] ** 2 + q[3] ** 2), -1, 1))))
            rows.append(dict(grip=float(a[3]), az=float(a[2]), ax=float(a[0]), ay=float(a[1]),
                             grasped=bool(info['grasped']), height=float(info['cube_height']),
                             lin=float(np.linalg.norm(obs[OBS_LAYOUT['cube_linvel']])),
                             ang=float(np.linalg.norm(obs[OBS_LAYOUT['cube_angvel']])),
                             rel_z=float(obs[OBS_LAYOUT['pinch_to_cube']][2]), left=bool(c[0]), right=bool(c[1]),
                             opening=float(obs[OBS_LAYOUT['gripper_opening']][0]), tilt=tilt, phase=phase,
                             success=bool(info['is_success'])))
        episodes.append(rows)
    env.close()
    return episodes


def student_rows(seed):
    eps = collections.defaultdict(list)
    with open(audit / f'seed{seed}/policy-audit/traces.csv') as f:
        for r in csv.DictReader(f):
            eps[int(r['episode'])].append(dict(
                grip=float(r['action_grip']), az=float(r['action_z']), ax=float(r['action_x']), ay=float(r['action_y']),
                grasped=r['grasped'] == 'True', height=float(r['cube_height']), lin=float(r['linear_speed']),
                ang=float(r['angular_speed']), rel_z=float(r['pre_cube_minus_pinch_z'] or 0),
                left=r['contact_left_pad'] == 'True', right=r['contact_right_pad'] == 'True',
                opening=float(r['opening']), tilt=float(r['tilt_deg']), success=r['success'] == 'True'))
    return [eps[k] for k in sorted(eps)]


def report(name, episodes):
    ms = [metrics(e) for e in episodes]
    succ = sum(any(r['success'] for r in e) for e in episodes)
    print(f'\n== {name}: success {succ}/{len(episodes)}')
    keys = ['close_to_up', 'pads_at_up', 'open_at_up', 'held_steps', 'max_lin', 'max_ang', 'max_tilt',
            'max_cmd_xy', 'mean_cmd_xy', 'x_reversals', 'slip_z_mm', 'one_pad_frac']
    for k in keys:
        v = [m[k] for m in ms if m and m.get(k) is not None]
        if v:
            v = [float(x) for x in v]
            print(f'  {k:13s} median {st.median(v):8.3f}  p90 {np.percentile(v, 90):8.3f}  n={len(v)}')


ex = expert_rows()
report('EXPERT', ex)
# expert close-phase durations by phase label
durs = []
for e in ex:
    n = sum(1 for r in e if r['phase'] == 'close')
    durs.append(n)
print('  expert close-phase steps median', st.median(durs), 'min', min(durs), 'max', max(durs))
for s in (0, 1, 2):
    report(f'STUDENT seed {s}', student_rows(s))
