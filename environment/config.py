"""
Central configuration for the MARL autonomous highway system.
All hyperparameters are defined here to avoid magic numbers scattered across files.
"""

# ─────────────────────────────────────────────
# ENVIRONMENT
# ─────────────────────────────────────────────
ENV_CONFIG = {
    # Number of RL-controlled agents
    "controlled_vehicles": 4,
    # Total vehicles in scene (controlled + background IDM drivers)
    "vehicles_count": 12,
    # Lane structure
    "lanes_count": 4,
    "road_length": 1000,          # metres
    # Simulation speed
    "simulation_frequency": 15,   # Hz
    "policy_frequency": 5,        # Hz (action frequency)
    "duration": 40,               # seconds per episode
    # Sensor range for partial observability (metres)
    "observation_range": 150.0,
    # Max number of nearby vehicles each agent observes
    "vehicles_in_obs": 5,
    # Vehicle features: [presence, x, y, vx, vy, cos_h, sin_h]
    "features": ["presence", "x", "y", "vx", "vy", "cos_h", "sin_h"],
    # Speed limits
    "speed_min": 20.0,            # m/s (~72 km/h)
    "speed_max": 35.0,            # m/s (~126 km/h)
    "initial_speed": 25.0,
    # Whether to normalise observations
    "normalize_obs": True,
    # Rendering
    "show_trajectories": True,
    "render_agent": True,
    # Action space: DiscreteMetaAction
    # 0=LANE_LEFT, 1=IDLE, 2=LANE_RIGHT, 3=FASTER, 4=SLOWER
    "action_type": "DiscreteMetaAction",
}

# ─────────────────────────────────────────────
# REWARD SHAPING
# ─────────────────────────────────────────────
REWARD_CONFIG = {
    "w_speed":       1.0,   # Normalized speed reward
    "w_collision":   5.0,   # Collision penalty (large)
    "w_lane_change": 0.1,   # Penalize unnecessary lane changes
    "w_headway":     0.2,   # Bonus for safe following distance
    "safe_headway":  2.0,   # Seconds of minimum time headway
}

# ─────────────────────────────────────────────
# SAFETY CONSTRAINT (Lagrangian)
# ─────────────────────────────────────────────
SAFETY_CONFIG = {
    # Maximum allowed collisions per 1000 km
    "collision_threshold_per_1000km": 0.5,
    # Initial Lagrange multiplier value
    "lambda_init": 0.1,
    # Learning rate for the dual variable (lambda)
    "lambda_lr": 0.01,
    # Minimum / maximum clamp for lambda
    "lambda_min": 0.0,
    "lambda_max": 10.0,
    # Rolling window for collision rate estimation (episodes)
    "collision_window": 100,
}

# ─────────────────────────────────────────────
# NEURAL NETWORK
# ─────────────────────────────────────────────
NETWORK_CONFIG = {
    # Observation dimension: vehicles_in_obs × len(features)
    # = 5 × 7 = 35
    "obs_dim": 35,
    # Global state dimension for centralized critic:
    # controlled_vehicles × obs_dim = 4 × 35 = 140
    "global_state_dim": 140,
    # Number of discrete actions
    "action_dim": 5,
    # Actor hidden size
    "actor_hidden": 128,
    # Critic hidden size
    "critic_hidden": 256,
    # Use GRU for temporal context (True = LSTM-like memory)
    "use_gru": True,
    "gru_hidden": 128,
}

# ─────────────────────────────────────────────
# PPO / TRAINING
# ─────────────────────────────────────────────
TRAIN_CONFIG = {
    "total_episodes":    5000,
    "rollout_length":    1024,    # Steps before a policy update
    "batch_size":        256,
    "update_epochs":     10,      # PPO update passes over buffer
    # Discount
    "gamma":             0.99,
    # GAE lambda
    "gae_lambda":        0.95,
    # PPO clip
    "clip_eps":          0.2,
    # Entropy bonus (encourages exploration)
    "entropy_coeff":     0.01,
    # Value function loss coefficient
    "vf_coeff":          0.5,
    # Gradient clipping
    "max_grad_norm":     0.5,
    # Learning rates
    "actor_lr":          3e-4,
    "critic_lr":         1e-3,
    # Evaluation frequency (episodes)
    "eval_freq":         100,
    "eval_episodes":     10,
    # Checkpoint directory
    "checkpoint_dir":    "checkpoints",
    "log_dir":           "logs",
    # Random seed
    "seed":              42,
    # Device: 'cpu' or 'cuda'
    "device":            "cpu",
}
