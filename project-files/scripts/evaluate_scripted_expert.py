"""Evaluate the scripted stacking expert on a fixed pose set and enforce a success gate."""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np

PROJECT_FILES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_FILES))
from agents.common import load_config, load_eval_set, make_stack_config, write_json  # noqa: E402
from agents.train_ppo import repo_path  # noqa: E402
from environments.scripted_policy import ScriptedStackPolicy  # noqa: E402
from environments.stacking_env import StackingEnv  # noqa: E402
from scripts.evaluate_final_test import wilson  # noqa: E402


def evaluate(config_path, pose_path, output, min_success_rate=0.95):
    config_path, pose_path, output = map(repo_path, (config_path, pose_path, output))
    config = load_config(config_path)
    cfg = make_stack_config(config['env'])
    evaluation = load_eval_set(pose_path)
    env = StackingEnv(config=cfg)
    episodes = []
    try:
        for index, pose in enumerate(evaluation['poses']):
            policy = ScriptedStackPolicy(cfg)
            obs, _ = env.reset(seed=int(evaluation['generator']['seed']) + index,
                               options={'movable_pose': pose})
            for step in range(cfg.max_steps):
                action = policy.act(obs)
                obs, _, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    break
            episodes.append({'episode': index, 'success': bool(info['is_success']),
                             'steps': step + 1, 'placement': policy.placement,
                             'failure': info.get('failure')})
    finally:
        env.close()
    successes = sum(row['success'] for row in episodes)
    usable = sum(row['success'] and row['placement'] == 'placed' for row in episodes)
    payload = {
        'config': str(config_path),
        'eval_set': str(pose_path),
        'eval_set_sha256': hashlib.sha256(pose_path.read_bytes()).hexdigest(),
        'episodes': episodes,
        'summary': {'attempted': len(episodes), 'successes': successes,
                    'success_rate': successes / len(episodes),
                    'wilson95': wilson(successes, len(episodes)),
                    'usable_episodes': usable,
                    'min_success_rate': min_success_rate,
                    'passed': usable >= int(np.ceil(min_success_rate * len(episodes) - 1e-9))},
    }
    write_json(output, payload)
    print(f"EXPERT_SUCCESS={successes}/{len(episodes)} USABLE={usable}/{len(episodes)} "
          f"RATE={successes / len(episodes):.3f} "
          f"CI95={payload['summary']['wilson95']} OUTPUT={output}", flush=True)
    if not payload['summary']['passed']:
        raise RuntimeError('Scripted expert failed the predeclared yaw-randomization gate')
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--eval-set', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--min-success-rate', type=float, default=0.95)
    args = parser.parse_args()
    evaluate(args.config, args.eval_set, args.output, args.min_success_rate)


if __name__ == '__main__':
    main()
