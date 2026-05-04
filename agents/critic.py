"""
Centralized Critic network.

Used ONLY during training (CTDE paradigm).
Input: concatenation of all agents' observations → global state vector.
Output: scalar state-value V(s).

Architecture:
  Linear(global_state_dim → 256) → LayerNorm → ReLU
  Linear(256 → 256) → LayerNorm → ReLU
  Linear(256 → 1)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from environment.config import NETWORK_CONFIG


class CriticNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        in_dim = NETWORK_CONFIG["global_state_dim"]
        hidden = NETWORK_CONFIG["critic_hidden"]

        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.0)
                nn.init.zeros_(m.bias)
        # Small init for value head
        nn.init.orthogonal_(self.net[-1].weight, gain=0.01)

    def forward(self, global_state: torch.Tensor) -> torch.Tensor:
        """
        Args:
            global_state : (batch, global_state_dim)
        Returns:
            value        : (batch, 1)
        """
        if global_state.dim() == 1:
            global_state = global_state.unsqueeze(0)
        return self.net(global_state)
