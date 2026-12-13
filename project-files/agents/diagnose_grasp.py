"""Compare a saved deterministic policy with the scripted expert at the nominal pose."""
from pathlib import Path
import argparse
import csv
import sys

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agents.common import load_config, load_eval_set, make_env_fn, make_stack_config, sb3_actor
from agents.train_ppo import repo_path, source_files
from environments.stacking_env import StackingEnv
from environments.scripted_policy import ScriptedStackPolicy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    args = parser.parse_args()
    run = repo_path(args.run_dir)
    output = run / 'grasp-diagnostic.csv'
    if output.exists():
        parser.error(f'Refusing to overwrite {output}')
    cfg = make_stack_config(load_config(run / 'config.yaml')['env'])
    pose = load_eval_set(run / 'eval_set.json')['nominal_pose']
    model_path, stats_path = source_files(run, transfer=False, checkpoint_steps=None)
    torch.set_num_threads(1)
    model = PPO.load(str(model_path), device='cpu')
    base = DummyVecEnv([make_env_fn(cfg)])
    normalized = None
    rows = []
    try:
        normalized = VecNormalize.load(str(stats_path), base)
        normalized.training = False
        normalized.norm_reward = False
        expert = ScriptedStackPolicy(cfg)
        for label, actor in [('policy', sb3_actor(model, normalized)), ('scripted', expert.act)]:
            env = StackingEnv(config=cfg)
            try:
                obs, _ = env.reset(seed=0, options={'movable_pose': pose})
                for step in range(cfg.max_steps):
                    action = np.asarray(actor(obs))
                    phase = expert.phase if label == 'scripted' else ''
                    obs, reward, terminated, truncated, info = env.step(action)
                    contacts = env._scan_contacts()
                    cube = env._cube_xyz()
                    pinch = env.kin.pinch_position(env._data)
                    row = dict(actor=label, step=step + 1, phase=phase,
                               ax=float(action[0]), ay=float(action[1]), az=float(action[2]),
                               grip_action=float(action[3]), opening=env._gripper_opening(),
                               distance=float(np.linalg.norm(cube - pinch)),
                               pinch_z=float(pinch[2]), cube_height=info['cube_height'],
                               grasped=info['grasped'], stage=info['stage'],
                               reward=reward, success=info['is_success'], **contacts)
                    rows.append(row)
                    if step % 10 == 0 or terminated or truncated:
                        print(f'{label} step={step+1} grip={action[3]:+.2f} '
                              f'open={row["opening"]:.3f} dz_action={action[2]:+.2f} '
                              f'pads={int(contacts["left_pad"])}/{int(contacts["right_pad"])} '
                              f'grasp={info["grasped"]} height={info["cube_height"]:.4f} '
                              f'success={info["is_success"]}', flush=True)
                    if terminated or truncated:
                        break
            finally:
                env.close()
        with output.open('x', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f'CSV={output}', flush=True)
    finally:
        (normalized if normalized is not None else base).close()


if __name__ == '__main__':
    main()
