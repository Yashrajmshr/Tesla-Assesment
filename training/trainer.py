"""
Main training loop for MAPPO on the multi-agent highway environment.

Flow per episode:
  1. Reset env → get obs_list
  2. While not done:
       a. Agent selects actions from obs_list
       b. Env steps → next_obs, rewards, dones
       c. Push transition to RolloutBuffer
  3. If buffer full → run PPO update
  4. Safety monitor updates collision rate
  5. Log metrics every episode; checkpoint periodically
"""

import os
import random
import time
import numpy as np
import torch
from tqdm import tqdm

from environment.highway_env_wrapper import HighwayMultiAgentEnv
from agents.mappo_agent import MAPPOAgent
from training.rollout_buffer import RolloutBuffer
from training.safety_monitor import SafetyMonitor
from utils.logger import Logger
from environment.config import TRAIN_CONFIG, NETWORK_CONFIG


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class Trainer:
    def __init__(self):
        set_seed(TRAIN_CONFIG["seed"])

        self.env     = HighwayMultiAgentEnv()
        self.n_agents = NETWORK_CONFIG["global_state_dim"] // NETWORK_CONFIG["obs_dim"]
        self.agent   = MAPPOAgent()
        self.buffer  = RolloutBuffer(n_agents=self.n_agents)
        self.monitor = SafetyMonitor(n_agents=self.n_agents)
        self.logger  = Logger(log_dir=TRAIN_CONFIG["log_dir"])

        os.makedirs(TRAIN_CONFIG["checkpoint_dir"], exist_ok=True)

        self.best_reward    = -float("inf")
        self.global_step    = 0
        self.update_count   = 0

    # ──────────────────────────────────────────────────────────────────
    # Main train entry point
    # ──────────────────────────────────────────────────────────────────

    def train(self):
        total_episodes = TRAIN_CONFIG["total_episodes"]
        eval_freq      = TRAIN_CONFIG["eval_freq"]
        print(f"\n{'='*60}")
        print("  MAPPO Highway Training - " + str(total_episodes) + " episodes")
        print("  Agents: " + str(self.n_agents) + " | Device: " + TRAIN_CONFIG['device'])
        print("  Safety threshold: " + str(self.monitor.threshold) + " collisions/1000 km")
        print(f"{'='*60}\n")

        pbar = tqdm(range(1, total_episodes + 1), desc="Training", unit="ep")

        for episode in pbar:
            ep_metrics = self._run_episode(training=True)

            # ── Log every episode ──
            safety_info = self.monitor.summary()
            self.logger.log(
                episode=episode,
                **ep_metrics,
                **{f"safety/{k}": v for k, v in safety_info.items()},
                lambda_=self.agent._lambda.item(),
            )

            # ── Periodic evaluation ──
            if episode % eval_freq == 0:
                eval_metrics = self._evaluate(n_episodes=TRAIN_CONFIG["eval_episodes"])
                print(
                    "\n[Eval @ ep " + str(episode) + "] "
                    "reward=" + str(round(eval_metrics['eval/mean_reward'], 2)) + "  "
                    "speed=" + str(round(eval_metrics['eval/mean_speed'], 1)) + " m/s  "
                    "col/1000km=" + str(round(safety_info['rolling_collision_rate_per_1000km'], 3)) + "  "
                    "lam=" + str(round(self.agent._lambda.item(), 4))
                )
                self.logger.log(episode=episode, **eval_metrics)

                # ── Checkpoint ──
                if eval_metrics["eval/mean_reward"] > self.best_reward:
                    self.best_reward = eval_metrics["eval/mean_reward"]
                    self.agent.save(
                        os.path.join(TRAIN_CONFIG["checkpoint_dir"], "best.pt")
                    )

            # ── Progress bar ──
            pbar.set_postfix({
                "r": str(round(ep_metrics.get('train/episode_reward', 0), 2)),
                "col/1kkm": str(round(safety_info['rolling_collision_rate_per_1000km'], 3)),
                "lam": str(round(self.agent._lambda.item(), 3)),
            })

        # Final checkpoint
        self.agent.save(os.path.join(TRAIN_CONFIG["checkpoint_dir"], "final.pt"))
        self.logger.close()
        print("\n[Trainer] Training complete.")

    # ──────────────────────────────────────────────────────────────────
    # Single episode rollout
    # ──────────────────────────────────────────────────────────────────

    def _run_episode(self, training: bool = True) -> dict:
        obs_list, _ = self.env.reset(seed=TRAIN_CONFIG["seed"])
        hidden = [None] * self.n_agents

        episode_reward   = 0.0
        episode_steps    = 0
        episode_collisions = 0
        episode_speeds   = []

        done = False

        while not done:
            # ── Agent selects actions ──
            actions, log_probs, hidden, _ = self.agent.select_actions(
                obs_list, hidden, deterministic=not training
            )

            # ── Env step ──
            next_obs, rewards, dones, truncs, info = self.env.step(actions)

            # ── Metrics ──
            episode_reward += float(np.mean(rewards))
            episode_steps  += 1
            collision_flags = self.env.get_collision_flags()
            episode_collisions += int(any(collision_flags))
            episode_speeds.append(float(np.mean(self.env.get_speeds())))

            # ── Global state for critic ──
            global_state = self.env.get_global_state(obs_list)
            value = self.agent.get_value(global_state)

            # ── Buffer ──
            if training:
                self.buffer.add(
                    obs_list, actions, log_probs, rewards, dones,
                    value, global_state
                )
                self.global_step += 1

                # ── PPO update when buffer is full ──
                if self.global_step % TRAIN_CONFIG["rollout_length"] == 0:
                    # Bootstrap value
                    next_gs  = self.env.get_global_state(next_obs)
                    last_val = self.agent.get_value(next_gs)
                    self.buffer.compute_advantages_and_returns(last_value=last_val)
                    update_metrics = self.agent.update(
                        self.buffer,
                        current_collision_rate=self.monitor.collision_rate_per_1000km,
                    )
                    self.buffer.reset()
                    self.update_count += 1

            obs_list = next_obs
            done = all(dones) or all(truncs)

        # ── Safety monitor update ──
        self.monitor.record_episode(
            n_collisions=episode_collisions,
            steps=episode_steps,
            speeds=episode_speeds,
        )

        return {
            "train/episode_reward": episode_reward,
            "train/episode_steps":  episode_steps,
            "train/mean_speed":     float(np.mean(episode_speeds)) if episode_speeds else 0.0,
            "train/collisions":     episode_collisions,
        }

    # ──────────────────────────────────────────────────────────────────
    # Evaluation
    # ──────────────────────────────────────────────────────────────────

    def _evaluate(self, n_episodes: int = 10) -> dict:
        rewards, speeds, collisions = [], [], []
        for _ in range(n_episodes):
            m = self._run_episode(training=False)
            rewards.append(m["train/episode_reward"])
            speeds.append(m["train/mean_speed"])
            collisions.append(m["train/collisions"])

        return {
            "eval/mean_reward":     float(np.mean(rewards)),
            "eval/std_reward":      float(np.std(rewards)),
            "eval/mean_speed":      float(np.mean(speeds)),
            "eval/mean_collisions": float(np.mean(collisions)),
        }
