"""Capture every rendered frame of one learned-policy rollout (poster images; no training)."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import torch

from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from PIL import Image

PF = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PF))
from agents.inference import load_sb3_policy_for_inference  # noqa: E402
from agents.common import load_config, make_env_fn, make_stack_config, sb3_actor  # noqa: E402
from environments.stacking_env import StackingEnv  # noqa: E402


def main(run, poses, context, out, size):
    cfg = make_stack_config(load_config(run / 'config.yaml')['env'])
    pose = json.loads(poses.read_text())['contexts'][context]['first_pose']
    model = load_sb3_policy_for_inference(run / 'final_model.zip')
    vec = VecNormalize.load(str(run / 'vecnormalize.pkl'), DummyVecEnv([make_env_fn(cfg)]))
    vec.training = False; vec.norm_reward = False
    act = sb3_actor(model, vec)
    env = StackingEnv(config=cfg, render_mode='rgb_array', render_size=size)
    obs, _ = env.reset(options={'movable_pose': pose})
    env.physics.model.vis.global_.offwidth = max(size[1], 640)
    env.physics.model.vis.global_.offheight = max(size[0], 480)
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(env.render()).save(out / 'f000.png')
    log = []
    for step in range(1, cfg.max_steps + 1):
        obs, r, term, trunc, info = env.step(act(obs))
        Image.fromarray(env.render()).save(out / f'f{step:03d}.png')
        s = info.get('stack', {})
        log.append((step, round(float(obs[19]), 3) if len(obs) > 19 else None, info['stage'], s.get('released'), s.get('supported')))
        if term or trunc: break
    print(info['is_success'], step); [print(l) for l in log]


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', type=Path, required=True); ap.add_argument('--poses', type=Path, required=True)
    ap.add_argument('--context', type=int, default=0); ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--height', type=int, default=1080); ap.add_argument('--width', type=int, default=1440)
    a = ap.parse_args()
    main(a.run, a.poses, a.context, a.out, (a.height, a.width))
