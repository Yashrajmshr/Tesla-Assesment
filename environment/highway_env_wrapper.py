"""
Highway environment wrapper with:
  - Multi-agent MultiAgentObservation + MultiAgentAction
  - Partial observability (sensor range clipping)
  - Custom reward shaping
  - Global state accessor for centralized critic
"""

import numpy as np
import gymnasium as gym
import highway_env  # noqa: F401 — registers highway-v0

from environment.config import ENV_CONFIG, REWARD_CONFIG


class HighwayMultiAgentEnv:
    """
    Thin wrapper around highway-v0 that exposes a clean multi-agent interface:

        obs_list, info  = env.reset()
        obs_list, rewards, dones, truncs, info = env.step(actions)
        global_state    = env.get_global_state(obs_list)

    Where obs_list is a list of length N (one per controlled agent).
    """

    def __init__(self, render_mode: str | None = None):
        n_agents  = ENV_CONFIG["controlled_vehicles"]
        n_feat    = len(ENV_CONFIG["features"])
        n_veh_obs = ENV_CONFIG["vehicles_in_obs"]

        env_kwargs = {
            "id": "highway-v0",
            "config": {
                # ── Vehicles ──
                "controlled_vehicles": n_agents,
                "vehicles_count":      ENV_CONFIG["vehicles_count"],
                "lanes_count":         ENV_CONFIG["lanes_count"],
                # ── Observation (per agent) ──
                "observation": {
                    "type": "MultiAgentObservation",
                    "observation_config": {
                        "type": "Kinematics",
                        "vehicles_count":   n_veh_obs,
                        "features":         ENV_CONFIG["features"],
                        "absolute":         False,    # relative coordinates
                        "normalize":        ENV_CONFIG["normalize_obs"],
                        "clip":             True,
                        "see_behind":       True,     # partial obs still limited by range
                    },
                },
                # ── Action (per agent) ──
                "action": {
                    "type": "MultiAgentAction",
                    "action_config": {
                        "type": ENV_CONFIG["action_type"],
                        "target_speeds": np.linspace(
                            ENV_CONFIG["speed_min"],
                            ENV_CONFIG["speed_max"],
                            5,
                        ).tolist(),
                    },
                },
                # ── Timing ──
                "simulation_frequency": ENV_CONFIG["simulation_frequency"],
                "policy_frequency":     ENV_CONFIG["policy_frequency"],
                "duration":             ENV_CONFIG["duration"],
                # ── Reward (base) — we override below ──
                "reward_speed_range":  [ENV_CONFIG["speed_min"], ENV_CONFIG["speed_max"]],
                "collision_reward":    -ENV_CONFIG["speed_max"],   # will be overridden
                "high_speed_reward":    1.0,
                "lane_change_reward":   0.0,
                "normalize_reward":     False,
                # ── Safety ──
                "offroad_terminal": True,
                # ── Rendering ──
                "show_trajectories": ENV_CONFIG["show_trajectories"],
                "render_agent":      ENV_CONFIG["render_agent"],
            },
        }

        if render_mode:
            env_kwargs["render_mode"] = render_mode

        self._env = gym.make(**env_kwargs)
        self.n_agents    = n_agents
        self.obs_shape   = (n_veh_obs * n_feat,)   # flat
        self.n_actions   = 5                         # DiscreteMetaAction
        self._prev_actions: list[int] = [1] * n_agents   # IDLE

    # ──────────────────────────────────────────
    # Public interface
    # ──────────────────────────────────────────

    def reset(self, seed: int | None = None):
        raw_obs, info = self._env.reset(seed=seed)
        self._prev_actions = [1] * self.n_agents
        obs_list = self._process_obs(raw_obs)
        return obs_list, info

    def step(self, actions: list[int]):
        """
        actions : list of ints, length = n_agents
        Returns : obs_list, rewards, dones, truncs, info
        """
        # highway-env expects a tuple for multi-agent
        raw_obs, raw_rewards, terminated, truncated, info = self._env.step(
            tuple(actions)
        )

        obs_list = self._process_obs(raw_obs)
        rewards  = self._shape_rewards(raw_rewards, actions, info)

        # Unpack per-agent done flags
        if isinstance(terminated, (tuple, list)):
            dones  = list(terminated)
            truncs = list(truncated) if isinstance(truncated, (tuple, list)) else [truncated] * self.n_agents
        else:
            dones  = [terminated] * self.n_agents
            truncs = [truncated]  * self.n_agents

        self._prev_actions = actions
        return obs_list, rewards, dones, truncs, info

    def render(self):
        return self._env.render()

    def close(self):
        self._env.close()

    def get_global_state(self, obs_list: list[np.ndarray]) -> np.ndarray:
        """
        Concatenate all agents' observations into a single global-state vector.
        Used ONLY by the centralized critic during training.
        Shape: (n_agents × obs_dim,)
        """
        return np.concatenate(obs_list, axis=0).astype(np.float32)

    def get_collision_flags(self) -> list[bool]:
        """Return per-agent crash flags by inspecting the underlying env."""
        vehicles = self._env.unwrapped.controlled_vehicles
        return [v.crashed for v in vehicles]

    def get_speeds(self) -> list[float]:
        """Return per-agent current speed (m/s)."""
        vehicles = self._env.unwrapped.controlled_vehicles
        return [float(v.speed) for v in vehicles]

    # ──────────────────────────────────────────
    # Internal helpers
    # ──────────────────────────────────────────

    def _process_obs(self, raw_obs) -> list[np.ndarray]:
        """
        Convert multi-agent raw observation tuple → list of flat numpy arrays.
        Each array: shape (vehicles_in_obs × n_features,)
        Also applies range-based masking to simulate partial observability.
        """
        obs_list = []
        for agent_obs in raw_obs:
            flat = np.array(agent_obs, dtype=np.float32).flatten()
            flat = self._mask_out_of_range(flat)
            obs_list.append(flat)
        return obs_list

    def _mask_out_of_range(self, flat_obs: np.ndarray) -> np.ndarray:
        """
        Zero out vehicles that are beyond the sensor range.
        Assumes normalised x/y in [-1, 1] and road_length / lane_width for scaling.
        The first row is ego (always visible); subsequent rows are other vehicles.
        """
        n_feat    = len(ENV_CONFIG["features"])
        n_veh_obs = ENV_CONFIG["vehicles_in_obs"]
        obs_range = ENV_CONFIG["observation_range"]

        # Approximate scale factors for un-normalising (highway-env defaults)
        x_scale = 100.0  # metres
        y_scale = 4.0    # lane width

        obs = flat_obs.reshape(n_veh_obs, n_feat)
        for i in range(1, n_veh_obs):          # skip ego row (i=0)
            if obs[i, 0] < 0.5:               # presence < 0.5 → not present
                continue
            dx = obs[i, 1] * x_scale
            dy = obs[i, 2] * y_scale
            dist = np.sqrt(dx**2 + dy**2)
            if dist > obs_range:
                obs[i] = 0.0                   # masked out
        return obs.flatten()

    def _shape_rewards(
        self,
        raw_rewards,
        actions: list[int],
        info: dict,
    ) -> list[float]:
        """
        Override highway-env's default reward with our multi-objective shaping.
        r_i = w_speed * v_norm - w_collision * crashed - w_lane_change * changed - w_headway * headway_bonus
        """
        speeds    = self.get_speeds()
        collisions = self.get_collision_flags()
        v_min, v_max = ENV_CONFIG["speed_min"], ENV_CONFIG["speed_max"]
        w = REWARD_CONFIG

        rewards = []
        for i in range(self.n_agents):
            v_norm    = (speeds[i] - v_min) / (v_max - v_min + 1e-8)
            r_speed   = w["w_speed"] * np.clip(v_norm, 0.0, 1.0)
            r_crash   = -w["w_collision"] * float(collisions[i])
            r_lc      = -w["w_lane_change"] * float(actions[i] in (0, 2))  # left/right
            rewards.append(float(r_speed + r_crash + r_lc))

        return rewards
