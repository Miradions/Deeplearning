"""Paired evaluation-time gripper diagnostic for saved imitation (or PPO) policies.

Runs one saved final policy twice on the same saved poses, with the same frozen
normalizer and deterministic actor mean:

* ``control``: the unmodified policy output (must reproduce ``evaluation.json``);
* ``snapped``: identical, except the gripper command is replaced by its sign
  (+1 open when >= 0, -1 closed otherwise). The scripted expert only ever emits
  +1 or -1, so this tests whether partially weakened gripper commands contribute
  to the observed grasp loss after lift.

Only the gripper entry changes; dx, dy, dz are passed through untouched. This is a
diagnostic post-processing of actions, not a retrained policy, and must be
reported as such. Nothing is trained, saved over or normalized differently.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

PROJECT_FILES = Path(__file__).resolve().parents[1]
if str(PROJECT_FILES) not in sys.path:
    sys.path.insert(0, str(PROJECT_FILES))

from agents.common import (  # noqa: E402
    evaluate_on_poses, load_config, load_eval_set, make_env_fn, make_stack_config, sb3_actor,
)
from agents.train_ppo import repo_path, source_files  # noqa: E402


def digest(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def snap_gripper(action) -> np.ndarray:
    """Return a copy with only the last (gripper) entry replaced by +1 or -1."""
    action = np.array(action, dtype=np.float32, copy=True)
    action[..., -1] = np.where(action[..., -1] >= 0.0, 1.0, -1.0)
    return action


def exact_mcnemar(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the two discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


class GripperCounter:
    """Wrap ``act`` and count how far raw gripper commands were from +-1."""

    def __init__(self, act, snap: bool):
        self.act, self.snap = act, snap
        self.steps = self.weak_half = self.changed = 0

    def __call__(self, obs):
        action = np.asarray(self.act(obs), dtype=np.float32)
        grip = float(action[-1])
        self.steps += 1
        self.weak_half += abs(grip) < 0.5
        self.changed += abs(grip) < 0.999
        return snap_gripper(action) if self.snap else action

    def stats(self) -> dict:
        return {'steps': self.steps,
                'fraction_raw_abs_grip_lt_0_5': self.weak_half / max(1, self.steps),
                'fraction_raw_abs_grip_lt_0_999': self.changed / max(1, self.steps)}


def run(run_dir: Path, *, episodes: int | None = None, check_reproduction: bool = True) -> dict:
    run_dir = repo_path(run_dir)
    config = load_config(run_dir / 'config.yaml')
    cfg = make_stack_config(config['env'])
    torch.set_num_threads(config.get('train', {}).get('torch_threads', 1))
    model_path, stats_path = source_files(run_dir, transfer=False, checkpoint_steps=None)
    eval_path = run_dir / 'eval_set.json'
    poses = load_eval_set(eval_path)['poses'][:episodes]
    vec = DummyVecEnv([make_env_fn(cfg)])
    env = None
    try:
        vec = VecNormalize.load(str(stats_path), vec)
        vec.training = False
        vec.norm_reward = False
        before = (vec.obs_rms.mean.copy(), vec.obs_rms.var.copy(), float(vec.obs_rms.count))
        actor = sb3_actor(PPO.load(str(model_path), device='cpu'), vec)
        env = make_env_fn(cfg)()
        results = {}
        for name, snap in (('control', False), ('snapped', True)):
            counter = GripperCounter(actor, snap)
            summary, records = evaluate_on_poses(env, counter, poses)
            results[name] = {'summary': summary, 'gripper_commands': counter.stats(),
                             'episodes': records}
            print(name, 'success=', summary['success_rate'], 'grasp=', summary['grasp_rate'],
                  'mean_max_stage=', summary['mean_max_stage'], flush=True)
        after = (vec.obs_rms.mean, vec.obs_rms.var, float(vec.obs_rms.count))
        if not (np.array_equal(before[0], after[0]) and np.array_equal(before[1], after[1])
                and before[2] == after[2]):
            raise RuntimeError('Normalization statistics changed during evaluation')
    finally:
        if env is not None:
            env.close()
        vec.close()

    control = [e['success'] for e in results['control']['episodes']]
    snapped = [e['success'] for e in results['snapped']['episodes']]
    reproduced = None
    if check_reproduction and episodes is None:
        original = json.loads((run_dir / 'evaluation.json').read_text())['episodes']
        reproduced = [e['success'] for e in original] == control
        if not reproduced:
            raise RuntimeError('Control did not reproduce evaluation.json per-pose successes')
    b = sum((not x) and y for x, y in zip(control, snapped))
    c = sum(x and (not y) for x, y in zip(control, snapped))
    return {
        'kind': 'gripper_snap_paired_evaluation',
        'created_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'run': str(run_dir), 'model': str(model_path), 'normalizer': str(stats_path),
        'eval_set': str(eval_path),
        'sha256': {'model': digest(model_path), 'normalizer': digest(stats_path),
                   'config': digest(run_dir / 'config.yaml'), 'eval_set': digest(eval_path)},
        'episodes': len(poses),
        'definition': 'snapped = control with gripper action replaced by +1 if >= 0 else -1; '
                      'dx, dy, dz unchanged; deterministic actor mean; frozen normalizer.',
        'warning': 'Evaluation-time action post-processing, not a trained policy. Same 50 '
                   'development poses as before; not an untouched test set.',
        'control_reproduces_saved_evaluation': reproduced,
        'paired': {'control_successes': sum(control), 'snapped_successes': sum(snapped),
                   'control_fail_snapped_success': b, 'control_success_snapped_fail': c,
                   'exact_mcnemar_p_two_sided': exact_mcnemar(b, c)},
        'conditions': results,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--output', type=Path, required=True,
                        help='new JSON file; an existing file is never overwritten')
    parser.add_argument('--episodes', type=int,
                        help='engineering smoke checks only; skips the reproduction check')
    args = parser.parse_args(argv)
    output = repo_path(args.output)
    if output.exists():
        parser.error(f'{output} already exists')
    report = run(args.run_dir, episodes=args.episodes)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2, default=float)
    print('PAIRED=', json.dumps(report['paired']), flush=True)
    print(f'REPORT={output}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
