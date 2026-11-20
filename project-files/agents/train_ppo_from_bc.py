"""PPO fine-tuning that starts from a behaviour-cloning student and keeps an imitation loss.

Method (declared in journal section 20.4 / 21):

* **Initialisation:** actor weights from a saved imitation student (``train_bc.py`` run).
  Its frozen observation normalizer is reused and stays frozen during PPO, because
  the actor was fitted on exactly those statistics.
* **Small exploration noise:** the Gaussian log-std (frozen at 0 during imitation) is
  reset to ``log(init_std)`` and is then learned by PPO as usual.
* **Critic warm-up:** for the first ``critic_warmup_rollouts`` rollouts only the value
  loss is optimised; actor and log-std do not change. These interactions count
  towards the PPO budget.
* **Retained imitation loss (DAPG-style):** after warm-up, every PPO minibatch adds
  ``bc_coef * bc_decay**k * MSE(actor_mean(demo_obs), demo_action)`` on a random batch of
  the student's own training demonstrations, where ``k`` counts post-warm-up rollouts.

Everything else is the stock SB3 2.4.1 PPO update (copied below so the two additions
are explicit), with the PPO hyperparameters, environment, reward and evaluation set
taken unchanged from the student's saved configuration. Output is an ordinary PPO run
directory (config.yaml, final/best model + normalizer, eval_log.csv, checkpoints), so
``evaluate.py`` and the audits work on it.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import math
import os
import signal
import sys
import time
from pathlib import Path

for _thread_var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_thread_var, '1')

import numpy as np
import stable_baselines3
import torch as th
import yaml
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.utils import explained_variance
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor, VecNormalize
from torch.nn import functional as F

PROJECT_FILES = Path(__file__).resolve().parents[1]
if str(PROJECT_FILES) not in sys.path:
    sys.path.insert(0, str(PROJECT_FILES))

from agents.callbacks import HeldOutEvalCallback, RewardTermLogger  # noqa: E402
from agents.common import (  # noqa: E402
    collect_versions, evaluate_on_poses, load_config, load_eval_set, make_env_fn,
    make_stack_config, sb3_actor, write_json,
)
from agents.train_bc import load_demonstrations, raw_actor_mean  # noqa: E402
from agents.train_ppo import repo_path, validate_config  # noqa: E402

SB3_VERSION = '2.4.1'   # train() below is a copy of this version's PPO.train


class BCRegularizedPPO(PPO):
    """SB3 PPO with an optional value-only warm-up and a decaying imitation loss."""

    def setup_bc(self, demo_obs, demo_actions, *, bc_coef, bc_decay, bc_batch_size,
                 critic_warmup_rollouts, seed, actor_lr_ramp_rollouts=0):
        self.demo_obs = th.as_tensor(demo_obs, dtype=th.float32, device=self.device)
        self.demo_actions = th.as_tensor(demo_actions, dtype=th.float32, device=self.device)
        self.bc_coef, self.bc_decay = float(bc_coef), float(bc_decay)
        self.bc_batch_size = int(bc_batch_size)
        self.critic_warmup_rollouts = int(critic_warmup_rollouts)
        self.actor_lr_ramp_rollouts = int(actor_lr_ramp_rollouts)
        self.rollouts_trained = 0
        self.bc_rng = np.random.default_rng(seed)
        if self.actor_lr_ramp_rollouts > 0:
            # Separate parameter groups so the actor's learning rate can ramp up from zero
            # after the critic-only phase (PIRLNav-style gradual hand-over). Adam normalises
            # gradients, so the ramp must act on the learning rate, not on the loss.
            actor = {id(p) for p in self._actor_params()} | {id(self.policy.log_std)}
            params = list(self.policy.parameters())
            self.policy.optimizer = self.policy.optimizer_class(
                [{'params': [p for p in params if id(p) in actor]},
                 {'params': [p for p in params if id(p) not in actor]}],
                lr=self.lr_schedule(1), **self.policy.optimizer_kwargs)

    def actor_lr_scale(self) -> float:
        k = self.rollouts_trained - self.critic_warmup_rollouts
        if k < 0:
            return 0.0
        ramp = getattr(self, 'actor_lr_ramp_rollouts', 0)
        return 1.0 if ramp <= 0 else min(1.0, (k + 1) / ramp)

    def _actor_params(self):
        p = self.policy
        return [*p.mlp_extractor.policy_net.parameters(), *p.action_net.parameters(),
                *p.pi_features_extractor.parameters()]

    def current_bc_coef(self) -> float:
        k = self.rollouts_trained - self.critic_warmup_rollouts
        return 0.0 if k < 0 or self.bc_coef == 0 else self.bc_coef * self.bc_decay ** k

    def train(self) -> None:
        warmup = self.rollouts_trained < self.critic_warmup_rollouts
        bc_coef = self.current_bc_coef()
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        actor_scale = self.actor_lr_scale()
        if getattr(self, 'actor_lr_ramp_rollouts', 0) > 0:
            groups = self.policy.optimizer.param_groups
            groups[0]['lr'] = groups[1]['lr'] * actor_scale
        clip_range = self.clip_range(self._current_progress_remaining)
        if self.clip_range_vf is not None:
            clip_range_vf = self.clip_range_vf(self._current_progress_remaining)

        entropy_losses, pg_losses, value_losses, clip_fractions, bc_losses = [], [], [], [], []
        approx_kl_divs = []
        continue_training = True
        log_std_before = self.policy.log_std.detach().clone()
        actor_before = [p.detach().clone() for p in self._actor_params()] if warmup else None
        for epoch in range(self.n_epochs):
            approx_kl_divs = []
            for rollout_data in self.rollout_buffer.get(self.batch_size):
                actions = rollout_data.actions
                if isinstance(self.action_space, spaces.Discrete):
                    actions = rollout_data.actions.long().flatten()
                values, log_prob, entropy = self.policy.evaluate_actions(rollout_data.observations, actions)
                values = values.flatten()
                advantages = rollout_data.advantages
                if self.normalize_advantage and len(advantages) > 1:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
                ratio = th.exp(log_prob - rollout_data.old_log_prob)
                policy_loss_1 = advantages * ratio
                policy_loss_2 = advantages * th.clamp(ratio, 1 - clip_range, 1 + clip_range)
                policy_loss = -th.min(policy_loss_1, policy_loss_2).mean()
                pg_losses.append(policy_loss.item())
                clip_fractions.append(th.mean((th.abs(ratio - 1) > clip_range).float()).item())
                if self.clip_range_vf is None:
                    values_pred = values
                else:
                    values_pred = rollout_data.old_values + th.clamp(
                        values - rollout_data.old_values, -clip_range_vf, clip_range_vf)
                value_loss = F.mse_loss(rollout_data.returns, values_pred)
                value_losses.append(value_loss.item())
                entropy_loss = -th.mean(-log_prob) if entropy is None else -th.mean(entropy)
                entropy_losses.append(entropy_loss.item())

                if warmup:
                    # Value-only warm-up: the actor and log-std receive no gradient.
                    loss = self.vf_coef * value_loss
                else:
                    loss = policy_loss + self.ent_coef * entropy_loss + self.vf_coef * value_loss
                    if bc_coef > 0:
                        index = self.bc_rng.integers(0, len(self.demo_obs), self.bc_batch_size)
                        index = th.as_tensor(index, device=self.device)
                        prediction = raw_actor_mean(self.policy, self.demo_obs[index])
                        bc_loss = th.square(prediction - self.demo_actions[index]).mean()
                        bc_losses.append(bc_loss.item())
                        loss = loss + bc_coef * bc_loss

                with th.no_grad():
                    log_ratio = log_prob - rollout_data.old_log_prob
                    approx_kl_div = th.mean((th.exp(log_ratio) - 1) - log_ratio).cpu().numpy()
                    approx_kl_divs.append(approx_kl_div)
                if self.target_kl is not None and approx_kl_div > 1.5 * self.target_kl:
                    continue_training = False
                    if self.verbose >= 1:
                        print(f'Early stopping at step {epoch} due to reaching max kl: {approx_kl_div:.2f}')
                    break

                self.policy.optimizer.zero_grad()
                loss.backward()
                th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()
            self._n_updates += 1
            if not continue_training:
                break
        if warmup and (not th.equal(log_std_before, self.policy.log_std.detach())
                       or any(not th.equal(a, p.detach()) for a, p in zip(actor_before, self._actor_params()))):
            raise RuntimeError('Actor or log_std changed during value-only warm-up')
        self.rollouts_trained += 1

        explained_var = explained_variance(self.rollout_buffer.values.flatten(),
                                           self.rollout_buffer.returns.flatten())
        self.logger.record('train/entropy_loss', np.mean(entropy_losses))
        self.logger.record('train/policy_gradient_loss', np.mean(pg_losses))
        self.logger.record('train/value_loss', np.mean(value_losses))
        self.logger.record('train/approx_kl', np.mean(approx_kl_divs) if approx_kl_divs else 0.0)
        self.logger.record('train/clip_fraction', np.mean(clip_fractions))
        self.logger.record('train/loss', loss.item())
        self.logger.record('train/explained_variance', explained_var)
        self.logger.record('train/std', th.exp(self.policy.log_std).mean().item())
        self.logger.record('train/critic_warmup', int(warmup))
        self.logger.record('train/actor_lr_scale', actor_scale)
        self.logger.record('train/bc_coef', bc_coef)
        self.logger.record('train/bc_mse', float(np.mean(bc_losses)) if bc_losses else float('nan'))
        self.logger.record('train/n_updates', self._n_updates, exclude='tensorboard')
        self.logger.record('train/clip_range', clip_range)


def file_hash(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(bc_run: Path, *, seed: int, total_timesteps: int, init_std: float, critic_warmup_rollouts: int,
        bc_coef: float, bc_decay: float, bc_batch_size: int, overrides=(), run_dir: Path | None = None,
        actor_lr_ramp_rollouts: int = 0) -> Path:
    if stable_baselines3.__version__ != SB3_VERSION:
        raise RuntimeError(f'train() is copied from SB3 {SB3_VERSION}; found {stable_baselines3.__version__}')
    if not (0 < init_std <= 1 and 0 < bc_decay <= 1 and bc_coef >= 0 and critic_warmup_rollouts >= 0
            and bc_batch_size > 0 and total_timesteps > 0 and actor_lr_ramp_rollouts >= 0):
        raise ValueError('Invalid fine-tuning settings')
    bc_run = repo_path(bc_run)
    bc_metadata = json.loads((bc_run / 'metadata.json').read_text(encoding='utf-8'))
    if bc_metadata.get('method') != 'behavior_cloning':
        raise ValueError('--bc-run must be a train_bc.py run directory')
    for name in ('final_model.zip', 'vecnormalize.pkl', 'config.yaml', 'eval_set.json', 'evaluation.json'):
        if not (bc_run / name).is_file():
            raise ValueError(f'Missing imitation artifact: {bc_run / name}')
    config = load_config(bc_run / 'config.yaml', list(overrides))
    config['name'] = 'ppo_from_bc_' + str(config.get('name', 'stack'))
    config['train']['total_timesteps'] = int(total_timesteps)
    config['train']['seeds'] = [seed]
    config['eval']['path'] = str(bc_run / 'eval_set.json')
    validate_config(config)
    env_config = make_stack_config(config['env'])
    eval_data = load_eval_set(bc_run / 'eval_set.json')
    demos = load_demonstrations(bc_metadata['dataset'], drop_failed=bool(bc_metadata.get('drop_failed_demos', False)))
    if make_stack_config(demos['config']['env']) != env_config:
        raise ValueError('Demonstration environment differs from the student configuration')

    if run_dir is None:
        stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        run_dir = repo_path(config['train'].get('output_dir', 'runs')) / f'ppo_from_bc_seed{seed}_{stamp}'
    run_dir = repo_path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / 'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
    (run_dir / 'eval_set.json').write_bytes((bc_run / 'eval_set.json').read_bytes())
    finetune = dict(init_std=init_std, critic_warmup_rollouts=critic_warmup_rollouts,
                    actor_lr_ramp_rollouts=actor_lr_ramp_rollouts, bc_coef=bc_coef,
                    bc_decay=bc_decay, bc_batch_size=bc_batch_size,
                    bc_loss='MSE of raw actor mean vs expert action on student training-split demonstrations',
                    normalizer='student normalizer reused and frozen (no running updates during PPO)')
    metadata = dict(
        method='ppo_from_bc', seed=seed, config=config, finetune=finetune, versions=collect_versions(),
        source_run=str(bc_run), source_model=str(bc_run / 'final_model.zip'),
        source_sha256={n: file_hash(bc_run / n) for n in ('final_model.zip', 'vecnormalize.pkl', 'config.yaml')},
        dataset=str(demos['dataset']), dataset_collection_transitions=bc_metadata['dataset_collection_transitions'],
        demo_train_transitions=int(demos['train_mask'].sum()), mode='transfer_from_bc',
        eval_sha256=file_hash(bc_run / 'eval_set.json'), eval_episodes=config['eval']['episodes'],
        started_utc=dt.datetime.now(dt.timezone.utc).isoformat())
    write_json(run_dir / 'metadata.json', metadata)
    print(f'RUN_DIR={run_dir}', flush=True)

    th.set_num_threads(config['train']['torch_threads'])
    vec = evaluator = model = None
    status = 'failed'
    began = time.perf_counter()
    try:
        factories = [make_env_fn(env_config) for _ in range(config['train']['n_envs'])]
        vec = (SubprocVecEnv(factories, start_method='spawn') if config['train']['vec_env'] == 'subproc'
               else DummyVecEnv(factories))
        vec = VecMonitor(vec, filename=str(run_dir / 'episodes.csv'), info_keywords=('is_success', 'ep_max_stage'))
        vec = VecNormalize.load(str(bc_run / 'vecnormalize.pkl'), vec)
        vec.training = False          # keep the statistics the actor was fitted on
        vec.norm_reward = False
        frozen_stats = (vec.obs_rms.mean.copy(), vec.obs_rms.var.copy(), float(vec.obs_rms.count))
        vec.seed(seed)
        ppo_options = copy.deepcopy(config['ppo'])
        ppo_options['policy_kwargs'] = dict(ppo_options.get('policy_kwargs', {}), log_std_init=math.log(init_std))
        model = BCRegularizedPPO('MlpPolicy', vec, device=config['train'].get('device', 'cpu'),
                                 seed=seed, verbose=1, **ppo_options)
        student = PPO.load(str(bc_run / 'final_model.zip'), device='cpu')
        state = student.policy.state_dict()
        state['log_std'] = th.full_like(state['log_std'], math.log(init_std))
        model.policy.load_state_dict(state)
        del student
        demo_obs = vec.normalize_obs(demos['observations'][demos['train_mask']]).astype(np.float32)
        model.setup_bc(demo_obs, demos['actions'][demos['train_mask']], bc_coef=bc_coef, bc_decay=bc_decay,
                       bc_batch_size=bc_batch_size, critic_warmup_rollouts=critic_warmup_rollouts, seed=seed,
                       actor_lr_ramp_rollouts=actor_lr_ramp_rollouts)

        # Sanity check: before any update the deterministic policy must reproduce the student.
        check_env = make_env_fn(env_config)()
        try:
            _, records = evaluate_on_poses(check_env, sb3_actor(model, vec), eval_data['poses'][:config['eval']['episodes']])
        finally:
            check_env.close()
        saved = json.loads((bc_run / 'evaluation.json').read_text(encoding='utf-8'))['episodes']
        reproduced = [r['success'] for r in records] == [r['success'] for r in saved[:len(records)]]
        metadata['initial_successes'] = sum(r['success'] for r in records)
        metadata['initial_reproduces_student'] = reproduced
        write_json(run_dir / 'metadata.json', metadata)
        print(f'INITIAL_SUCCESSES={metadata["initial_successes"]}/{len(records)} REPRODUCED={reproduced}', flush=True)
        if not reproduced:
            raise RuntimeError('Initial policy does not reproduce the imitation student')

        model.set_logger(configure(str(run_dir), ['stdout', 'csv', 'tensorboard']))
        evaluator = HeldOutEvalCallback(env_config, eval_data['poses'][:config['eval']['episodes']],
                                        config['eval']['freq'], run_dir, nominal_pose=eval_data['nominal_pose'])
        checkpoint = CheckpointCallback(
            save_freq=max(1, math.ceil(config['train']['checkpoint_freq'] / vec.num_envs)),
            save_path=str(run_dir / 'checkpoints'), name_prefix='ppo', save_vecnormalize=True)
        model.learn(total_timesteps=config['train']['total_timesteps'],
                    callback=[RewardTermLogger(4), checkpoint, evaluator], log_interval=1)
        if not (np.array_equal(vec.obs_rms.mean, frozen_stats[0]) and np.array_equal(vec.obs_rms.var, frozen_stats[1])
                and vec.obs_rms.count == frozen_stats[2]):
            raise RuntimeError('Normalization statistics changed during fine-tuning')
        status = 'complete'
    except KeyboardInterrupt:
        status = 'interrupted'
        print('Interrupted: saving the current model and normalization statistics.', flush=True)
    finally:
        try:
            if model is not None:
                model.save(run_dir / 'final_model')
                vec.save(str(run_dir / 'vecnormalize.pkl'))
            write_json(run_dir / 'summary.json', dict(
                method='ppo_from_bc', status=status, timesteps=model.num_timesteps if model else 0,
                requested_timesteps=config['train']['total_timesteps'],
                critic_warmup_interactions=critic_warmup_rollouts * config['ppo']['n_steps'] * config['train']['n_envs'],
                demonstration_collection_interactions=bc_metadata['dataset_collection_transitions'],
                initial_successes=metadata.get('initial_successes'),
                wall_seconds=time.perf_counter() - began,
                evaluation_seconds=evaluator.eval_seconds if evaluator else 0.0, run_dir=str(run_dir)))
        finally:
            if evaluator is not None:
                evaluator.close()
            if vec is not None:
                vec.close()
            if model is not None:
                model.logger.close()
    if status == 'interrupted':
        raise KeyboardInterrupt
    return run_dir


def continue_run(source: Path, *, extra_timesteps: int, run_dir: Path | None = None) -> Path:
    """Continue a finished PPO-from-imitation run for more interactions, nothing else changed.

    Loads the source run's final model (weights, noise level and optimizer state) and its
    frozen normalizer, keeps every PPO setting, uses no imitation loss (the source schedule
    had already decayed it to ~0) and no warm-up. Before training, the deterministic policy
    must reproduce the source's final development-set evaluation.
    """
    import csv
    if stable_baselines3.__version__ != SB3_VERSION:
        raise RuntimeError(f'train() is copied from SB3 {SB3_VERSION}; found {stable_baselines3.__version__}')
    if extra_timesteps <= 0:
        raise ValueError('extra timesteps must be positive')
    source = repo_path(source)
    source_metadata = json.loads((source / 'metadata.json').read_text(encoding='utf-8'))
    if source_metadata.get('method') != 'ppo_from_bc':
        raise ValueError('--continue-from must be a train_ppo_from_bc.py run directory')
    for name in ('final_model.zip', 'vecnormalize.pkl', 'config.yaml', 'eval_set.json', 'eval_log.csv'):
        if not (source / name).is_file():
            raise ValueError(f'Missing source artifact: {source / name}')
    config = load_config(source / 'config.yaml')
    config['train']['total_timesteps'] = int(extra_timesteps)
    validate_config(config)
    seed = int(source_metadata['seed'])
    env_config = make_stack_config(config['env'])
    eval_data = load_eval_set(source / 'eval_set.json')
    with (source / 'eval_log.csv').open(encoding='utf-8') as handle:
        last_eval = list(csv.DictReader(handle))[-1]
    if run_dir is None:
        stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        run_dir = repo_path(config['train'].get('output_dir', 'runs')) / f'ppo_from_bc_continued_seed{seed}_{stamp}'
    run_dir = repo_path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / 'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
    (run_dir / 'eval_set.json').write_bytes((source / 'eval_set.json').read_bytes())
    metadata = dict(
        method='ppo_from_bc', mode='continue', seed=seed, config=config, versions=collect_versions(),
        source_run=str(source), source_model=str(source / 'final_model.zip'),
        source_sha256={n: file_hash(source / n) for n in ('final_model.zip', 'vecnormalize.pkl', 'config.yaml')},
        source_finetune=source_metadata.get('finetune'), extra_timesteps=int(extra_timesteps),
        finetune=dict(bc_coef=0.0, critic_warmup_rollouts=0, actor_lr_ramp_rollouts=0,
                      note='continuation: optimizer state, noise level and frozen normalizer carried over'),
        dataset=source_metadata.get('dataset'),
        dataset_collection_transitions=source_metadata.get('dataset_collection_transitions'),
        eval_sha256=file_hash(source / 'eval_set.json'), eval_episodes=config['eval']['episodes'],
        started_utc=dt.datetime.now(dt.timezone.utc).isoformat())
    write_json(run_dir / 'metadata.json', metadata)
    print(f'RUN_DIR={run_dir}', flush=True)
    th.set_num_threads(config['train']['torch_threads'])
    vec = evaluator = model = None
    status = 'failed'
    began = time.perf_counter()
    try:
        factories = [make_env_fn(env_config) for _ in range(config['train']['n_envs'])]
        vec = (SubprocVecEnv(factories, start_method='spawn') if config['train']['vec_env'] == 'subproc'
               else DummyVecEnv(factories))
        vec = VecMonitor(vec, filename=str(run_dir / 'episodes.csv'), info_keywords=('is_success', 'ep_max_stage'))
        vec = VecNormalize.load(str(source / 'vecnormalize.pkl'), vec)
        vec.training = False
        vec.norm_reward = False
        frozen_stats = (vec.obs_rms.mean.copy(), vec.obs_rms.var.copy(), float(vec.obs_rms.count))
        vec.seed(seed)
        from stable_baselines3.common.save_util import load_from_zip_file
        saved, params, _ = load_from_zip_file(str(source / 'final_model.zip'), device='cpu')
        ppo_options = copy.deepcopy(config['ppo'])
        model = BCRegularizedPPO('MlpPolicy', vec, device=config['train'].get('device', 'cpu'),
                                 seed=seed, verbose=1, **ppo_options)
        model.policy.load_state_dict(params['policy'])
        # A gradual-handover source saved a two-group (actor / critic) optimizer; rebuild the
        # same layout (ramp already complete, scale 1) so its Adam state loads exactly.
        source_ramp = int((source_metadata.get('finetune') or {}).get('actor_lr_ramp_rollouts', 0) or 0)
        model.setup_bc(np.zeros((1, 51), np.float32), np.zeros((1, 4), np.float32), bc_coef=0.0, bc_decay=1.0,
                       bc_batch_size=1, critic_warmup_rollouts=0, seed=seed,
                       actor_lr_ramp_rollouts=1 if source_ramp > 0 else 0)
        model.policy.optimizer.load_state_dict(params['policy.optimizer'])
        model.num_timesteps = int(saved['num_timesteps'])
        model._n_updates = int(saved.get('_n_updates', 0))
        initial_steps = model.num_timesteps
        check_env = make_env_fn(env_config)()
        try:
            _, records = evaluate_on_poses(check_env, sb3_actor(model, vec),
                                           eval_data['poses'][:config['eval']['episodes']])
        finally:
            check_env.close()
        expected = round(float(last_eval['success_rate']) * len(records))
        metadata['initial_successes'] = sum(r['success'] for r in records)
        metadata['initial_reproduces_source_final_eval'] = metadata['initial_successes'] == expected
        metadata['initial_timesteps'] = initial_steps
        write_json(run_dir / 'metadata.json', metadata)
        print(f'INITIAL_SUCCESSES={metadata["initial_successes"]}/{len(records)} '
              f'SOURCE_FINAL={expected}/{len(records)} AT={initial_steps}', flush=True)
        if metadata['initial_successes'] != expected:
            raise RuntimeError('Loaded policy does not reproduce the source final evaluation')
        model.set_logger(configure(str(run_dir), ['stdout', 'csv', 'tensorboard']))
        evaluator = HeldOutEvalCallback(env_config, eval_data['poses'][:config['eval']['episodes']],
                                        config['eval']['freq'], run_dir, nominal_pose=eval_data['nominal_pose'])
        checkpoint = CheckpointCallback(
            save_freq=max(1, math.ceil(config['train']['checkpoint_freq'] / vec.num_envs)),
            save_path=str(run_dir / 'checkpoints'), name_prefix='ppo', save_vecnormalize=True)
        model.learn(total_timesteps=int(extra_timesteps), callback=[RewardTermLogger(4), checkpoint, evaluator],
                    log_interval=1, reset_num_timesteps=False)
        if not (np.array_equal(vec.obs_rms.mean, frozen_stats[0]) and np.array_equal(vec.obs_rms.var, frozen_stats[1])
                and vec.obs_rms.count == frozen_stats[2]):
            raise RuntimeError('Normalization statistics changed during fine-tuning')
        status = 'complete'
    except KeyboardInterrupt:
        status = 'interrupted'
        print('Interrupted: saving the current model and normalization statistics.', flush=True)
    finally:
        try:
            if model is not None:
                model.save(run_dir / 'final_model')
                vec.save(str(run_dir / 'vecnormalize.pkl'))
            write_json(run_dir / 'summary.json', dict(
                method='ppo_from_bc', mode='continue', status=status,
                timesteps=model.num_timesteps if model else 0, extra_timesteps=int(extra_timesteps),
                initial_successes=metadata.get('initial_successes'),
                wall_seconds=time.perf_counter() - began,
                evaluation_seconds=evaluator.eval_seconds if evaluator else 0.0, run_dir=str(run_dir)))
        finally:
            if evaluator is not None:
                evaluator.close()
            if vec is not None:
                vec.close()
            if model is not None:
                model.logger.close()
    if status == 'interrupted':
        raise KeyboardInterrupt
    return run_dir


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--bc-run', type=Path, help='train_bc.py run directory (new fine-tuning run)')
    source.add_argument('--continue-from', type=Path,
                        help='finished train_ppo_from_bc.py run to continue for --total-timesteps more')
    parser.add_argument('--seed', type=int, help='required with --bc-run')
    parser.add_argument('--total-timesteps', type=int, default=1_024_000, help='includes critic warm-up')
    parser.add_argument('--init-std', type=float, default=0.3)
    parser.add_argument('--critic-warmup-rollouts', type=int, default=10)
    parser.add_argument('--actor-lr-ramp-rollouts', type=int, default=0,
                        help='after the critic-only warm-up, ramp the actor learning rate from 0 over this many rollouts')
    parser.add_argument('--bc-coef', type=float, default=1.0)
    parser.add_argument('--bc-decay', type=float, default=0.99, help='per post-warm-up rollout')
    parser.add_argument('--bc-batch-size', type=int, default=256)
    parser.add_argument('--set', action='append', default=[], metavar='SECTION.KEY=VALUE',
                        help='engineering overrides only (e.g. local smoke runs)')
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args(argv)

    def stop_training(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop_training)
    try:
        if args.continue_from is not None:
            continue_run(args.continue_from, extra_timesteps=args.total_timesteps, run_dir=args.run_dir)
        else:
            if args.seed is None:
                raise ValueError('--seed is required with --bc-run')
            run(args.bc_run, seed=args.seed, total_timesteps=args.total_timesteps, init_std=args.init_std,
                critic_warmup_rollouts=args.critic_warmup_rollouts, bc_coef=args.bc_coef, bc_decay=args.bc_decay,
                bc_batch_size=args.bc_batch_size, overrides=args.set, run_dir=args.run_dir,
                actor_lr_ramp_rollouts=args.actor_lr_ramp_rollouts)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == '__main__':
    sys.exit(main())
