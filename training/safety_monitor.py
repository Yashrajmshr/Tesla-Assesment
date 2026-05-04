"""
Safety Monitor.

Tracks:
  - Total distance driven (km) per episode
  - Number of collisions per episode
  - Rolling collision rate per 1,000 km (over a sliding window of episodes)
  - Whether the Lagrangian safety constraint is being violated
"""

from collections import deque
import numpy as np

from environment.config import ENV_CONFIG, SAFETY_CONFIG, TRAIN_CONFIG


# Speed of simulation: timestep duration in seconds
_TIMESTEP_DURATION = 1.0 / ENV_CONFIG["policy_frequency"]   # 0.2 s per step


class SafetyMonitor:
    """
    Maintained by the Trainer. Updated at the end of each episode.

    Usage:
        monitor = SafetyMonitor(n_agents=4)
        monitor.record_episode(n_collisions=1, steps=200, speeds=[25.1, 26.0, 24.8, 27.0])
        rate = monitor.collision_rate_per_1000km
        violated = monitor.constraint_violated
    """

    def __init__(self, n_agents: int):
        self.n_agents = n_agents
        self.window   = TRAIN_CONFIG["eval_freq"]   # rolling window in episodes
        self.threshold = SAFETY_CONFIG["collision_threshold_per_1000km"]

        # Sliding window queues
        self._collision_window = deque(maxlen=SAFETY_CONFIG["collision_window"])
        self._distance_window  = deque(maxlen=SAFETY_CONFIG["collision_window"])

        # Cumulative stats
        self.total_collisions  = 0
        self.total_distance_km = 0.0
        self.episode_count     = 0

    def record_episode(
        self,
        n_collisions: int,
        steps:        int,
        speeds:       list[float],
    ):
        """
        Call at end of each episode.

        Args:
            n_collisions : total agent-collisions this episode
            steps        : number of timesteps the episode ran
            speeds       : list of mean speed (m/s) per agent this episode
        """
        # Average distance driven by each agent this episode (km)
        avg_speed_ms  = float(np.mean(speeds)) if speeds else 0.0
        episode_dist  = (avg_speed_ms * steps * _TIMESTEP_DURATION) / 1000.0  # km

        self._collision_window.append(n_collisions)
        self._distance_window.append(episode_dist * self.n_agents)  # total agent-km

        self.total_collisions  += n_collisions
        self.total_distance_km += episode_dist * self.n_agents
        self.episode_count     += 1

    @property
    def collision_rate_per_1000km(self) -> float:
        """Rolling collision rate: collisions per 1,000 agent-km."""
        total_dist = sum(self._distance_window)
        total_col  = sum(self._collision_window)
        if total_dist < 1e-6:
            return 0.0
        return (total_col / total_dist) * 1000.0

    @property
    def cumulative_collision_rate(self) -> float:
        """Global (all-time) collision rate per 1,000 agent-km."""
        if self.total_distance_km < 1e-6:
            return 0.0
        return (self.total_collisions / self.total_distance_km) * 1000.0

    @property
    def constraint_violated(self) -> bool:
        return self.collision_rate_per_1000km > self.threshold

    def summary(self) -> dict:
        return {
            "rolling_collision_rate_per_1000km": round(self.collision_rate_per_1000km, 4),
            "cumulative_collision_rate_per_1000km": round(self.cumulative_collision_rate, 4),
            "total_collisions":  self.total_collisions,
            "total_distance_km": round(self.total_distance_km, 2),
            "constraint_violated": self.constraint_violated,
            "threshold": self.threshold,
        }
