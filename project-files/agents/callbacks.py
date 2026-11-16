"""Training callbacks: per-term reward logging and evaluation on the held-out set."""
from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from .common import REWARD_TERMS, StackingEnv, evaluate_on_poses, sb3_actor, write_json


class RewardTermLogger(BaseCallback):
    """Log each shaping term and the stage occupancy once per rollout.

    ``reward_terms/<name>`` is the mean raw value of that term over the rollout, and
    ``stage/frac_<k>`` the fraction of steps spent in stage k. Together they show which
    part of the task the agent is collecting reward from, which is what lets us say
    *why* a run learns or stalls instead of only reporting the total return.
    """

    def __init__(self, n_stages: int):
        super().__init__()
        self.n_stages = n_stages
        self._clear()

    def _clear(self):
        self._sums = {term: 0.0 for term in REWARD_TERMS}
        self._stage_counts = np.zeros(self.n_stages + 1)
        self._steps = 0
        self._episode_stages = []
        self._failures = 0

    def _on_step(self) -> bool:
        for info in self.locals['infos']:
            terms = info.get('reward_terms')
            if terms is None:
                continue
            for term in REWARD_TERMS:
                self._sums[term] += terms[term]
            self._stage_counts[info['stage']] += 1
            self._steps += 1
            if 'ep_max_stage' in info:
                self._episode_stages.append(info['ep_max_stage'])
                self._failures += int('failure' in info)
        return True

    def _on_rollout_end(self) -> None:
        if self._steps == 0:
            return
        for term in REWARD_TERMS:
            self.logger.record(f'reward_terms/{term}', self._sums[term] / self._steps)
        for stage, count in enumerate(self._stage_counts):
            self.logger.record(f'stage/frac_{stage}', count / self._steps)
        if self._episode_stages:
            stages = np.asarray(self._episode_stages)
            self.logger.record('episode/mean_max_stage', float(stages.mean()))
            self.logger.record('episode/grasp_rate', float((stages >= 1).mean()))
            self.logger.record('episode/failure_rate', self._failures / len(stages))
        self._clear()


class HeldOutEvalCallback(BaseCallback):
    """Score the deterministic policy on the fixed held-out start poses.

    Runs in the main process on a single environment, using the training run's current
    observation-normalisation statistics. Appends one row per evaluation to
    ``eval_log.csv`` (the file the learning-curve plots are built from) and keeps the
    best model so far.
    """

    def __init__(self, env_config, poses, eval_freq: int, run_dir: Path, nominal_pose=None):
        super().__init__()
        self.env_config = env_config
        self.poses = poses
        self.nominal_pose = nominal_pose
        self.eval_freq = int(eval_freq)
        self.run_dir = Path(run_dir)
        self.log_path = self.run_dir / 'eval_log.csv'
        self.best = (-1.0, -np.inf)
        self._last_eval = 0
        self._env = None
        self._start = None
        self.eval_seconds = 0.0
        if self.eval_freq <= 0 or not len(poses):
            raise ValueError('eval_freq and number of evaluation poses must be positive')

    def _init_callback(self) -> None:
        self._env = StackingEnv(config=self.env_config)
        self._start = time.time()
        self._last_eval = self.model.num_timesteps

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_eval >= self.eval_freq:
            self.evaluate()
        return True

    def _on_training_end(self) -> None:
        try:
            if self.num_timesteps != self._last_eval:
                self.evaluate()
        finally:
            self.close()

    def close(self) -> None:
        if self._env is not None:
            self._env.close()
            self._env = None

    def evaluate(self) -> dict:
        began = time.time()
        self._last_eval = self.num_timesteps
        act = sb3_actor(self.model, self.model.get_vec_normalize_env())
        summary, _ = evaluate_on_poses(self._env, act, self.poses)
        if self.nominal_pose is not None:
            nominal, _ = evaluate_on_poses(self._env, act, [self.nominal_pose])
            summary['nominal_success'] = nominal['success_rate']
            summary['nominal_max_stage'] = nominal['mean_max_stage']
        self.eval_seconds += time.time() - began

        row = {'timesteps': self.num_timesteps,
               'wall_seconds': round(time.time() - self._start, 1), **summary}
        new_file = not self.log_path.exists()
        with open(self.log_path, 'a', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            if new_file:
                writer.writeheader()
            writer.writerow(row)
        for key, value in summary.items():
            if isinstance(value, (int, float)):
                self.logger.record(f'eval/{key}', value)
        self.logger.dump(self.num_timesteps)

        score = (summary['success_rate'], summary['mean_return'])
        if score > self.best:
            self.best = score
            self.model.save(self.run_dir / 'best_model')
            vec_normalize = self.model.get_vec_normalize_env()
            if vec_normalize is not None:
                vec_normalize.save(str(self.run_dir / 'best_vecnormalize.pkl'))
            write_json(self.run_dir / 'best_eval.json', row)
        return summary
