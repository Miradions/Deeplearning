"""Inference-only loading helpers for Stable-Baselines3 checkpoints."""
from __future__ import annotations

from pathlib import Path


def load_sb3_policy_for_inference(model_path: str | Path, *, device: str = 'cpu'):
    """Load policy weights without restoring optimizer state."""
    from stable_baselines3.common.base_class import _convert_space
    from stable_baselines3.common.save_util import load_from_zip_file
    from stable_baselines3.common.utils import get_device

    resolved_device = get_device(device)
    model_data, params, _ = load_from_zip_file(str(model_path), device=resolved_device)
    if model_data is None or 'policy_class' not in model_data:
        raise ValueError(f'Checkpoint has no serialized policy metadata: {model_path}')
    if 'policy' not in params:
        raise ValueError(f'Checkpoint has no policy weights: {model_path}')

    observation_space = _convert_space(model_data['observation_space'])
    action_space = _convert_space(model_data['action_space'])
    policy_kwargs = dict(model_data['policy_kwargs'])
    policy_kwargs.pop('device', None)
    saved_net_arch = policy_kwargs.get('net_arch')
    if saved_net_arch and isinstance(saved_net_arch, list) and isinstance(saved_net_arch[0], dict):
        policy_kwargs['net_arch'] = saved_net_arch[0]
    policy = model_data['policy_class'](
        observation_space,
        action_space,
        lr_schedule=lambda _: 0.0,
        **policy_kwargs,
    )
    policy.to(resolved_device)
    policy.load_state_dict(params['policy'], strict=True)
    policy.set_training_mode(False)
    return policy
