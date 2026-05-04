"""
Rollout Buffer for MAPPO.

Stores transitions from N agents over T timesteps,
then computes Generalized Advantage Estimation (GAE) and returns.

Buffer layout per step (for all agents flattened):
  obs           : (T × N, obs_dim)
  actions       : (T × N,)
  log_probs     : (T × N,)
  rewards       : (T × N,)
  dones         : (T × N,)
  values        : (T × N,)
  global_states : (T,  global_state_dim)

After compute_advantages_and_returns():
  advantages    : (T × N,)
  returns       : (T × N,)
"""

import numpy as np
import torch

from environment.config import TRAIN_CONFIG, NETWORK_CONFIG


class RolloutBuffer:
    def __init__(self, n_agents: int):
        self.n_agents     = n_agents
        self.obs_dim      = NETWORK_CONFIG["obs_dim"]
        self.gs_dim       = NETWORK_CONFIG["global_state_dim"]
        self.gamma        = TRAIN_CONFIG["gamma"]
        self.gae_lambda   = TRAIN_CONFIG["gae_lambda"]
        self.capacity     = TRAIN_CONFIG["rollout_length"]
        self.ptr          = 0       # current write position
        self.full         = False

        self._allocate()

    def _allocate(self):
        T, N, D, G = self.capacity, self.n_agents, self.obs_dim, self.gs_dim
        self.obs           = np.zeros((T, N, D), dtype=np.float32)
        self.actions       = np.zeros((T, N),    dtype=np.int64)
        self.log_probs     = np.zeros((T, N),    dtype=np.float32)
        self.rewards       = np.zeros((T, N),    dtype=np.float32)
        self.dones         = np.zeros((T, N),    dtype=np.float32)
        self.values        = np.zeros((T, N),    dtype=np.float32)
        self.global_states = np.zeros((T, G),    dtype=np.float32)
        self.advantages    = np.zeros((T, N),    dtype=np.float32)
        self.returns       = np.zeros((T, N),    dtype=np.float32)

    def add(
        self,
        obs_list:     list,
        actions:      list,
        log_probs:    list,
        rewards:      list,
        dones:        list,
        value:        float,
        global_state: np.ndarray,
    ):
        """Store one timestep of data for all agents."""
        t = self.ptr
        for i in range(self.n_agents):
            self.obs[t, i]       = obs_list[i]
            self.actions[t, i]   = actions[i]
            self.log_probs[t, i] = log_probs[i]
            self.rewards[t, i]   = rewards[i]
            self.dones[t, i]     = float(dones[i])
            self.values[t, i]    = value / self.n_agents  # shared value split equally

        self.global_states[t] = global_state
        self.ptr = (self.ptr + 1) % self.capacity
        if self.ptr == 0:
            self.full = True

    def compute_advantages_and_returns(self, last_value: float = 0.0):
        """
        GAE(λ) advantage estimation:
            δ_t  = r_t + γ·V(s_{t+1}) - V(s_t)
            A_t  = Σ_{k=0}^{T-t} (γλ)^k · δ_{t+k}
        """
        T = self.capacity
        last_gae = np.zeros(self.n_agents, dtype=np.float32)

        for t in reversed(range(T)):
            if t == T - 1:
                next_value = last_value / self.n_agents
                next_non_terminal = 1.0 - self.dones[t]
            else:
                next_value        = self.values[t + 1]         # (N,)
                next_non_terminal = 1.0 - self.dones[t + 1]   # (N,)

            delta       = (self.rewards[t]
                           + self.gamma * next_value * next_non_terminal
                           - self.values[t])
            last_gae    = delta + self.gamma * self.gae_lambda * next_non_terminal * last_gae
            self.advantages[t] = last_gae

        self.returns = self.advantages + self.values

    def to_tensors(self, device: torch.device):
        """
        Flatten (T, N, …) → (T*N, …) and convert to tensors.
        Returns:
            obs, actions, log_probs, advantages, returns, global_states
        """
        T, N = self.capacity, self.n_agents

        def t(x): return torch.FloatTensor(x).to(device)
        def ti(x): return torch.LongTensor(x).to(device)

        obs_flat        = t(self.obs.reshape(T * N, -1))
        actions_flat    = ti(self.actions.reshape(T * N))
        log_probs_flat  = t(self.log_probs.reshape(T * N))
        advantages_flat = t(self.advantages.reshape(T * N))
        returns_flat    = t(self.returns.reshape(T * N))

        # global_states is per-timestep; repeat for each agent so indices align
        gs_repeated     = t(np.repeat(self.global_states, N, axis=0))

        return (obs_flat, actions_flat, log_probs_flat,
                advantages_flat, returns_flat, gs_repeated)

    def reset(self):
        self.ptr  = 0
        self.full = False
        self._allocate()

    @property
    def is_ready(self) -> bool:
        return self.full or (self.ptr == self.capacity)
