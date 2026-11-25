"""Evaluate a saved PPO policy on its fixed evaluation set without updating normalization."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

PROJECT_FILES = Path(__file__).resolve().parents[1]
if str(PROJECT_FILES) not in sys.path:
    sys.path.insert(0, str(PROJECT_FILES))

from agents.common import (  # noqa: E402
    evaluate_on_poses, load_config, load_eval_set, make_env_fn, make_stack_config,
    sb3_actor, write_json,
)
from agents.train_ppo import repo_path, source_files  # noqa: E402


def evaluate_run(run_dir: Path, *, best=False, episodes=None, output=None, eval_set=None) -> dict:
    run_dir = repo_path(run_dir)
    config = load_config(run_dir / 'config.yaml')
    cfg = make_stack_config(config['env'])
    torch.set_num_threads(config['train'].get('torch_threads', 1))
    model_path, stats_path = source_files(run_dir, transfer=best, checkpoint_steps=None)
    eval_path = repo_path(eval_set) if eval_set is not None else run_dir / 'eval_set.json'
    data = load_eval_set(eval_path)
    if episodes is not None and not 1 <= episodes <= len(data['poses']):
        raise ValueError('episodes must be between 1 and the evaluation dataset size')
    vec = DummyVecEnv([make_env_fn(cfg)])
    env = None
    try:
        vec = VecNormalize.load(str(stats_path), vec)
        vec.training = False
        vec.norm_reward = False
        from stable_baselines3.common.save_util import load_from_zip_file

        model_data, params, _ = load_from_zip_file(
            str(model_path), device="cpu"
        )

        policy = model_data["policy_class"](
            model_data["observation_space"],
            model_data["action_space"],
            lr_schedule=lambda _: 0.0,
            **model_data["policy_kwargs"],
        )

        policy.load_state_dict(params["policy"], strict=True)
        policy.set_training_mode(False)

        model = PPO.__new__(PPO)
        model.policy = policy

        actor = sb3_actor(model, vec)
        env = make_env_fn(cfg)()
        summary, records = evaluate_on_poses(env, actor, data['poses'][:episodes])
        nominal, _ = evaluate_on_poses(env, actor, [data['nominal_pose']])
        payload = {'model': str(model_path), 'normalization': str(stats_path),
                   'eval_set': str(eval_path),
                   'summary': summary, 'nominal': nominal, 'episodes': records}
        if output is not None:
            write_json(repo_path(output), payload)
        print(json.dumps(summary, indent=2))
        return payload
    finally:
        if env is not None:
            env.close()
        vec.close()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--best', action='store_true')
    parser.add_argument('--episodes', type=int, help='omit to evaluate all 20 poses')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--eval-set', type=Path, help='evaluate another pose set without modifying the run')
    args = parser.parse_args(argv)
    try:
        evaluate_run(args.run_dir, best=args.best, episodes=args.episodes, output=args.output,
                     eval_set=args.eval_set)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == '__main__':
    sys.exit(main())
