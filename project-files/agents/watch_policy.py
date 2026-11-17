"""Watch or export a saved PPO policy using its matching observation-normalization file."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

PROJECT_FILES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_FILES))
from agents.common import load_config, load_eval_set, make_env_fn, make_stack_config, sb3_actor  # noqa: E402
from agents.train_ppo import repo_path, source_files  # noqa: E402
from environments.stacking_env import StackingEnv  # noqa: E402
from gym_aloha.constants import DT  # noqa: E402


def watch(run_dir, *, best=False, episodes=3, nominal=False, viewer=True,
          video=None, speed=1.0, hold=True, eval_set=None):
    if episodes <= 0 or speed <= 0:
        raise ValueError('episodes and speed must be positive')
    run_dir = repo_path(run_dir)
    config = load_config(run_dir / 'config.yaml')
    cfg = make_stack_config(config['env'])
    model_path, stats_path = source_files(run_dir, transfer=best, checkpoint_steps=None)
    eval_path = repo_path(eval_set) if eval_set is not None else run_dir / 'eval_set.json'
    data = load_eval_set(eval_path)
    print(f'Evaluation poses: {eval_path}; nominal={nominal}', flush=True)
    poses = [data['nominal_pose']] if nominal else data['poses']
    torch.set_num_threads(1)
    model = PPO.load(str(model_path), device='cpu')
    print(f'Model: {model_path}; training transitions at save: {model.num_timesteps}', flush=True)
    if config['name'] == 'smoke':
        print('Engineering smoke model: successful learned behavior is not expected.', flush=True)
    normalized = DummyVecEnv([make_env_fn(cfg)])
    env = window = writer = None
    results = []
    try:
        normalized = VecNormalize.load(str(stats_path), normalized)
        normalized.training = False
        normalized.norm_reward = False
        actor = sb3_actor(model, normalized)
        env = StackingEnv(config=cfg, render_mode='rgb_array' if video else None)
        if video is not None:
            import imageio.v2 as imageio
            output = repo_path(video)
            if output.exists():
                raise ValueError(f'Refusing to overwrite {output}')
            output.parent.mkdir(parents=True, exist_ok=True)
            writer = imageio.get_writer(str(output), fps=int(round(1 / DT)))
        for episode in range(episodes):
            obs, _ = env.reset(options={'movable_pose': poses[episode % len(poses)]})
            if viewer and window is None:
                import mujoco.viewer
                window = mujoco.viewer.launch_passive(env.physics.model.ptr, env.physics.data.ptr)
                window.cam.lookat[:] = [0.14, 0.5, 0.08]
                window.cam.distance = 1.0
                window.cam.azimuth = 90
                window.cam.elevation = -25
            total = 0.0
            for step in range(cfg.max_steps):
                began = time.perf_counter()
                obs, reward, terminated, truncated, info = env.step(actor(obs))
                total += reward
                if writer is not None:
                    writer.append_data(env.render())
                if window is not None:
                    if not window.is_running():
                        return results
                    window.sync()
                    time.sleep(max(0.0, DT / speed - (time.perf_counter() - began)))
                if terminated or truncated:
                    break
            result = {'episode': episode, 'success': info['is_success'],
                      'steps': step + 1, 'return': total, 'stage': info['ep_max_stage']}
            results.append(result)
            print(result, flush=True)
        if window is not None and hold:
            print('Finished. Close the viewer window to exit.', flush=True)
            while window.is_running():
                window.sync()
                time.sleep(0.02)
        return results
    finally:
        if writer is not None:
            writer.close()
        if window is not None:
            window.close()
        if env is not None:
            env.close()
        normalized.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--best', action='store_true')
    parser.add_argument('--episodes', type=int, default=3)
    parser.add_argument('--nominal', action='store_true')
    parser.add_argument('--eval-set', type=Path, help='use poses from this set instead of the saved run set')
    parser.add_argument('--viewer', action='store_true', help='also open a window when exporting video')
    parser.add_argument('--video', type=Path, help='MP4 export; otherwise opens the viewer by default')
    parser.add_argument('--speed', type=float, default=1.0)
    parser.add_argument('--no-hold', action='store_true')
    args = parser.parse_args(argv)
    try:
        watch(args.run_dir, best=args.best, episodes=args.episodes, nominal=args.nominal,
              viewer=args.viewer or args.video is None, video=args.video,
              speed=args.speed, hold=not args.no_hold, eval_set=args.eval_set)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == '__main__':
    sys.exit(main())
