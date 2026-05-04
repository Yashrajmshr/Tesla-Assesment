"""
Actor network for each agent.

Architecture:
  Linear(obs_dim → actor_hidden) → LayerNorm → ReLU
  [optional] GRU(actor_hidden)
  Linear(actor_hidden → action_dim)  →  softmax (at rollout time)

During training we output logits; softmax is applied externally
so we can compute entropy and log-probabilities cleanly.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from environment.config import NETWORK_CONFIG


class ActorNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        obs_dim    = NETWORK_CONFIG["obs_dim"]
        hidden     = NETWORK_CONFIG["actor_hidden"]
        action_dim = NETWORK_CONFIG["action_dim"]
        self.use_gru = NETWORK_CONFIG["use_gru"]

        # Feature extractor
        self.fc1 = nn.Linear(obs_dim, hidden)
        self.ln1 = nn.LayerNorm(hidden)

        # Temporal context via GRU (handles partial observability over time)
        if self.use_gru:
            gru_h = NETWORK_CONFIG["gru_hidden"]
            self.gru      = nn.GRUCell(hidden, gru_h)
            self.policy   = nn.Linear(gru_h, action_dim)
        else:
            self.fc2    = nn.Linear(hidden, hidden)
            self.ln2    = nn.LayerNorm(hidden)
            self.policy = nn.Linear(hidden, action_dim)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=0.01)
                nn.init.zeros_(m.bias)

    def forward(
        self,
        obs: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Args:
            obs    : (batch, obs_dim) or (obs_dim,)
            hidden : GRU hidden state (batch, gru_hidden) — None initialises to zeros
        Returns:
            logits : (batch, action_dim)
            hidden : updated GRU hidden state (or None if GRU disabled)
        """
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)

        x = F.relu(self.ln1(self.fc1(obs)))

        if self.use_gru:
            if hidden is None:
                hidden = torch.zeros(
                    obs.size(0), NETWORK_CONFIG["gru_hidden"], device=obs.device
                )
            hidden = self.gru(x, hidden)
            logits = self.policy(hidden)
        else:
            x = F.relu(self.ln2(self.fc2(x)))
            logits = self.policy(x)
            hidden = None

        return logits, hidden

    def get_action(
        self,
        obs: torch.Tensor,
        hidden: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """
        Sample an action from the policy.

        Returns:
            action   : scalar int tensor
            log_prob : log probability of chosen action
            entropy  : policy entropy
            hidden   : updated GRU hidden state
        """
        logits, hidden = self.forward(obs, hidden)
        dist    = torch.distributions.Categorical(logits=logits)
        action  = logits.argmax(dim=-1) if deterministic else dist.sample()
        log_prob = dist.log_prob(action)
        entropy  = dist.entropy()
        return action, log_prob, entropy, hidden

    def evaluate_actions(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """
        Evaluate log-prob and entropy for a batch of (obs, action) pairs.
        Used during the PPO update step.
        """
        logits, hidden = self.forward(obs, hidden)
        dist     = torch.distributions.Categorical(logits=logits)
        log_prob = dist.log_prob(actions)
        entropy  = dist.entropy()
        return log_prob, entropy, hidden
