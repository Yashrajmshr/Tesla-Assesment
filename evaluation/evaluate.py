"""
Evaluation script — loads a checkpoint and runs evaluation episodes.

Usage:
    python evaluate.py                          # uses best.pt
    python evaluate.py --checkpoint final.pt    # use specific checkpoint
    python evaluate.py --episodes 20            # number of eval episodes
    python evaluate.py --render                 # render one episode visually
"""

import argparse
import os
import numpy as np
import pandas as pd

from agents.mappo_agent import MAPPOAgent
from environment.highway_env_wrapper import HighwayMultiAgentEnv
from environment.config import TRAIN_CONFIG, NETWORK_CONFIG, SAFETY_CONFIG
from training.safety_monitor import SafetyMonitor


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate MAPPO Highway Agent")
    p.add_argument("--checkpoint", default="best.pt",
                   help="Checkpoint filename inside checkpoints/ dir")
    p.add_argument("--episodes", type=int, default=20,
                   help="Number of evaluation episodes")
    p.add_argument("--render", action="store_true",
                   help="Render one episode visually (requires display)")
    return p.parse_args()


def run_evaluation(checkpoint: str, n_episodes: int, render: bool = False):
    ckpt_path = os.path.join(TRAIN_CONFIG["checkpoint_dir"], checkpoint)
    n_agents  = NETWORK_CONFIG["global_state_dim"] // NETWORK_CONFIG["obs_dim"]

    # ── Load agent ──
    agent = MAPPOAgent()
    if os.path.exists(ckpt_path):
        agent.load(ckpt_path)
    else:
        print(f"[Eval] Checkpoint not found at {ckpt_path}. Running with random policy.")

    # ── Environment ──
    render_mode = "human" if render else None
    env = HighwayMultiAgentEnv(render_mode=render_mode)
    monitor = SafetyMonitor(n_agents=n_agents)

    # ── Collect metrics ──
    records = []
    print(f"\n[Eval] Running {n_episodes} episodes with checkpoint: {checkpoint}")
    print(f"{'─'*55}")

    for ep in range(1, n_episodes + 1):
        obs_list, _ = env.reset()
        hidden = [None] * n_agents
        done   = False

        ep_reward, ep_steps, ep_col, ep_speeds = 0.0, 0, 0, []

        while not done:
            actions, _, hidden, _ = agent.select_actions(
                obs_list, hidden, deterministic=True   # greedy at eval time
            )
            next_obs, rewards, dones, truncs, _ = env.step(actions)

            ep_reward += float(np.mean(rewards))
            ep_steps  += 1
            ep_col    += int(any(env.get_collision_flags()))
            ep_speeds.append(float(np.mean(env.get_speeds())))

            obs_list = next_obs
            done = all(dones) or all(truncs)

        monitor.record_episode(ep_col, ep_steps, ep_speeds)
        mean_spd = float(np.mean(ep_speeds)) if ep_speeds else 0.0
        records.append({
            "episode":       ep,
            "reward":        round(ep_reward, 3),
            "mean_speed_ms": round(mean_spd, 2),
            "mean_speed_kph": round(mean_spd * 3.6, 1),
            "collisions":    ep_col,
            "steps":         ep_steps,
        })
        print(
            f"  Ep {ep:3d} | reward={ep_reward:6.2f} | "
            f"speed={mean_spd*3.6:.1f} km/h | collisions={ep_col}"
        )

    env.close()

    # ── Summary ──
    df      = pd.DataFrame(records)
    safety  = monitor.summary()

    print(f"\n{'='*55}")
    print("  EVALUATION SUMMARY")
    print(f"{'='*55}")
    print(f"  Episodes           : {n_episodes}")
    print(f"  Mean reward        : {df['reward'].mean():.3f} ± {df['reward'].std():.3f}")
    print(f"  Mean speed         : {df['mean_speed_kph'].mean():.1f} km/h")
    print(f"  Total collisions   : {df['collisions'].sum()}")
    print(f"  Collision rate     : {safety['rolling_collision_rate_per_1000km']:.4f} / 1000 km")
    print(f"  Threshold          : {safety['threshold']} / 1000 km")
    print(f"  Constraint met     : {'✅ YES' if not safety['constraint_violated'] else '❌ NO'}")
    print(f"{'='*55}\n")

    # Save CSV
    out_path = os.path.join(TRAIN_CONFIG["log_dir"], "evaluation_results.csv")
    os.makedirs(TRAIN_CONFIG["log_dir"], exist_ok=True)
    df.to_csv(out_path, index=False)
    print("[Eval] Results saved -> " + out_path)

    return df, safety


if __name__ == "__main__":
    args = parse_args()
    run_evaluation(args.checkpoint, args.episodes, args.render)
