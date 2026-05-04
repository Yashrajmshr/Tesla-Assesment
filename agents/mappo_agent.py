"""
MAPPO Agent with Lagrangian Safety Constraint.

Implements:
  1. PPO clip objective for the actor (shared across all agents via parameter sharing)
  2. MSE value loss for the centralized critic
  3. Dual variable (lambda) update for the safety constraint:
       L(θ, λ) = E[Σ R_t] - λ × (collision_rate - threshold)
"""

import torch
import torch.nn as nn
import torch.optim as optim

from agents.actor import ActorNetwork
from agents.critic import CriticNetwork
from environment.config import TRAIN_CONFIG, SAFETY_CONFIG, NETWORK_CONFIG


class MAPPOAgent:
    """
    Single MAPPO agent that uses parameter sharing across all N vehicles.
    Each vehicle runs the same actor/critic but with its own local observation.

    During execution → actor uses local obs only.
    During training  → critic uses global state (all agents' obs concatenated).
    """

    def __init__(self, device: str | None = None):
        self.device = torch.device(
            device or TRAIN_CONFIG["device"]
        )

        # ── Networks ──
        self.actor  = ActorNetwork().to(self.device)
        self.critic = CriticNetwork().to(self.device)

        # ── Optimizers ──
        self.actor_optim  = optim.Adam(
            self.actor.parameters(),
            lr=TRAIN_CONFIG["actor_lr"],
            eps=1e-5,
        )
        self.critic_optim = optim.Adam(
            self.critic.parameters(),
            lr=TRAIN_CONFIG["critic_lr"],
            eps=1e-5,
        )

        # ── Lagrangian safety constraint ──
        # λ is a trainable scalar updated via gradient ascent
        self._lambda = torch.tensor(
            SAFETY_CONFIG["lambda_init"],
            dtype=torch.float32,
            device=self.device,
            requires_grad=False,
        )
        self.lambda_lr        = SAFETY_CONFIG["lambda_lr"]
        self.collision_thresh = SAFETY_CONFIG["collision_threshold_per_1000km"]

        # ── Config ──
        self.clip_eps    = TRAIN_CONFIG["clip_eps"]
        self.entropy_c   = TRAIN_CONFIG["entropy_coeff"]
        self.vf_coeff    = TRAIN_CONFIG["vf_coeff"]
        self.max_grad    = TRAIN_CONFIG["max_grad_norm"]
        self.n_epochs    = TRAIN_CONFIG["update_epochs"]
        self.batch_size  = TRAIN_CONFIG["batch_size"]
        self.n_agents    = NETWORK_CONFIG["global_state_dim"] // NETWORK_CONFIG["obs_dim"]

    # ──────────────────────────────────────────────────────────────────
    # Action selection (used during rollout collection)
    # ──────────────────────────────────────────────────────────────────

    @torch.no_grad()
    def select_actions(
        self,
        obs_list: list,
        hidden_states: list | None = None,
        deterministic: bool = False,
    ) -> tuple[list[int], list[float], list, list]:
        """
        Select actions for all N agents simultaneously.

        Args:
            obs_list      : list of np.ndarray, one per agent
            hidden_states : list of GRU hidden tensors (or None)
            deterministic : greedy action (for evaluation)

        Returns:
            actions    : list[int]
            log_probs  : list[float]
            new_hidden : list of updated hidden states
            entropies  : list[float]
        """
        if hidden_states is None:
            hidden_states = [None] * self.n_agents

        actions, log_probs, new_hidden, entropies = [], [], [], []

        for i, obs in enumerate(obs_list):
            obs_t = torch.FloatTensor(obs).to(self.device)
            action, lp, ent, h = self.actor.get_action(
                obs_t, hidden_states[i], deterministic=deterministic
            )
            actions.append(action.item())
            log_probs.append(lp.item())
            new_hidden.append(h)
            entropies.append(ent.item())

        return actions, log_probs, new_hidden, entropies

    # ──────────────────────────────────────────────────────────────────
    # Value estimation (used during rollout collection)
    # ──────────────────────────────────────────────────────────────────

    @torch.no_grad()
    def get_value(self, global_state) -> float:
        gs = torch.FloatTensor(global_state).to(self.device)
        return self.critic(gs).item()

    # ──────────────────────────────────────────────────────────────────
    # PPO Update
    # ──────────────────────────────────────────────────────────────────

    def update(self, buffer, current_collision_rate: float) -> dict:
        """
        Run `n_epochs` passes of PPO update over the rollout buffer.

        Args:
            buffer                 : RolloutBuffer instance
            current_collision_rate : recent collision rate per 1000 km

        Returns:
            dict of training metrics (losses, lambda, etc.)
        """
        # ── Compute advantages + returns ──
        buffer.compute_advantages_and_returns()

        # ── Convert buffer to tensors ──
        (obs_b, actions_b, old_log_probs_b,
         advantages_b, returns_b, global_states_b) = buffer.to_tensors(self.device)

        # Normalize advantages (per-agent, then flatten)
        advantages_b = (advantages_b - advantages_b.mean()) / (advantages_b.std() + 1e-8)

        total_actor_loss  = 0.0
        total_critic_loss = 0.0
        total_entropy     = 0.0
        n_batches         = 0

        n_samples = obs_b.shape[0]

        for _ in range(self.n_epochs):
            # Random mini-batch indices
            indices = torch.randperm(n_samples, device=self.device)

            for start in range(0, n_samples, self.batch_size):
                idx = indices[start: start + self.batch_size]
                if len(idx) < 2:
                    continue

                obs_mb          = obs_b[idx]
                actions_mb      = actions_b[idx]
                old_log_probs_mb = old_log_probs_b[idx]
                advantages_mb   = advantages_b[idx]
                returns_mb      = returns_b[idx]
                global_states_mb = global_states_b[idx]

                # ── Actor Loss ──
                new_log_probs, entropy, _ = self.actor.evaluate_actions(
                    obs_mb, actions_mb
                )
                ratio       = torch.exp(new_log_probs - old_log_probs_mb)
                surr1       = ratio * advantages_mb
                surr2       = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * advantages_mb
                actor_loss  = -torch.min(surr1, surr2).mean()

                # Add Lagrangian safety penalty
                safety_penalty = self._lambda * max(0.0, current_collision_rate - self.collision_thresh)
                actor_loss    = actor_loss + safety_penalty - self.entropy_c * entropy.mean()

                # ── Critic Loss ──
                values      = self.critic(global_states_mb).squeeze(-1)
                critic_loss = nn.functional.mse_loss(values, returns_mb)

                # ── Total Loss ──
                loss = actor_loss + self.vf_coeff * critic_loss

                self.actor_optim.zero_grad()
                self.critic_optim.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(),  self.max_grad)
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad)
                self.actor_optim.step()
                self.critic_optim.step()

                total_actor_loss  += actor_loss.item()
                total_critic_loss += critic_loss.item()
                total_entropy     += entropy.mean().item()
                n_batches         += 1

        # ── Lagrangian Dual Update ──
        # Gradient ASCENT on lambda: λ ← λ + lr × (c - threshold)
        constraint_violation = current_collision_rate - self.collision_thresh
        self._lambda = torch.clamp(
            self._lambda + self.lambda_lr * constraint_violation,
            SAFETY_CONFIG["lambda_min"],
            SAFETY_CONFIG["lambda_max"],
        )

        nb = max(n_batches, 1)
        return {
            "actor_loss":  total_actor_loss / nb,
            "critic_loss": total_critic_loss / nb,
            "entropy":     total_entropy / nb,
            "lambda":      self._lambda.item(),
        }

    # ──────────────────────────────────────────────────────────────────
    # Persistence
    # ──────────────────────────────────────────────────────────────────

    def save(self, path: str):
        torch.save({
            "actor":  self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "lambda": self._lambda.item(),
        }, path)
        print("[MAPPOAgent] Saved checkpoint -> " + path)

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self._lambda = torch.tensor(
            ckpt.get("lambda", SAFETY_CONFIG["lambda_init"]),
            device=self.device,
        )
        print("[MAPPOAgent] Loaded checkpoint <- " + path)
