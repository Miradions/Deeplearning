"""Inference-only loading helpers for Stable-Baselines3 checkpoints."""
from __future__ import annotations

from pathlib import Path


def load_sb3_policy_for_inference(model_path: str | Path, *, device: str = 'cpu'):
    """Load policy weights without restoring optimizer state."""
    from stable_baselines3.common.save_util import load_from_zip_file

    model_data, params, _ = load_from_zip_file(str(model_path), device=device)
    policy_kwargs = dict(model_data['policy_kwargs'])
    policy_kwargs['device'] = device
    policy = model_data['policy_class'](
        model_data['observation_space'],
        model_data['action_space'],
        lr_schedule=lambda _: 0.0,
        **policy_kwargs,
    )
    policy.load_state_dict(params['policy'], strict=True)
    policy.set_training_mode(False)
    return policy
