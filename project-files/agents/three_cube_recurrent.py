"""Small recurrent imitation actor for the exploratory three-cube extension."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from environments.scripted_policy import PHASES


class RecurrentStackActor(nn.Module):
    def __init__(self, hidden_size=128):
        super().__init__()
        self.memory = nn.GRU(51, hidden_size, batch_first=True)
        self.actions = nn.Linear(hidden_size, 4)
        self.phases = nn.Linear(hidden_size, len(PHASES))

    def forward(self, observations, hidden=None):
        features, hidden = self.memory(observations, hidden)
        return self.actions(features), self.phases(features), hidden


class RecurrentController:
    """Memory reset is controlled by the same scene/subtask sequencer as evaluation."""
    def __init__(self, network, mean, var):
        self.network = network.cpu().eval()
        self.mean = np.asarray(mean, dtype=np.float64)
        self.var = np.asarray(var, dtype=np.float64)
        self.reset()

    def reset(self):
        self.hidden = None

    def normalize_obs(self, observations):
        return np.clip((np.asarray(observations) - self.mean) /
                       np.sqrt(self.var + 1e-8), -10, 10).astype(np.float32)

    def __call__(self, observation):
        x = torch.from_numpy(self.normalize_obs(observation)).reshape(1, 1, 51)
        with torch.no_grad():
            actions, _, self.hidden = self.network(x, self.hidden)
        result = actions[0, 0].numpy().copy()
        result[:3] = np.clip(result[:3], -1, 1)
        result[3] = 1.0 if result[3] >= 0 else -1.0
        return result.astype(np.float32)

    def save(self, path):
        torch.save({'schema': 'three-cube-recurrent-v1',
                    'hidden_size': self.network.memory.hidden_size,
                    'state_dict': self.network.state_dict(),
                    'mean': self.mean, 'var': self.var}, path)

    @classmethod
    def load(cls, path):
        state = torch.load(path, map_location='cpu')
        if state['schema'] != 'three-cube-recurrent-v1':
            raise ValueError('Wrong recurrent checkpoint schema')
        network = RecurrentStackActor(state['hidden_size'])
        network.load_state_dict(state['state_dict'], strict=True)
        return cls(network, state['mean'], state['var'])
