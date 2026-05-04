"""
Visualization script.

Generates:
  1. Training curves  (reward, speed, collision rate, lambda)
  2. Speed–Safety scatter plot
  3. (Optional) Live episode rendering

Usage:
    python evaluation/visualize.py --csv logs/training_<timestamp>.csv
    python evaluation/visualize.py --render  (live episode with best checkpoint)
"""

import argparse
import os
import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # headless by default
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from environment.config import TRAIN_CONFIG, SAFETY_CONFIG


# ── Style ────────────────────────────────────────────────────────────────────
sns.set_theme(style="darkgrid", palette="muted")
COLORS = {
    "reward":    "#4C9BE8",
    "speed":     "#56D364",
    "collision": "#F85149",
    "lambda":    "#D2A8FF",
    "threshold": "#FF7B72",
}


def find_latest_csv(log_dir: str) -> str | None:
    files = sorted(glob.glob(os.path.join(log_dir, "training_*.csv")))
    return files[-1] if files else None


def smooth(values, window: int = 20) -> np.ndarray:
    """Simple moving average smoothing."""
    if len(values) < window:
        return np.array(values, dtype=float)
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="valid")


def plot_training_curves(csv_path: str, save_dir: str = "logs"):
    df = pd.read_csv(csv_path)
    os.makedirs(save_dir, exist_ok=True)

    # ── Figure ──────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(18, 12), facecolor="#0D1117")
    fig.suptitle(
        "MAPPO Highway Agent — Training Dashboard",
        fontsize=20, color="white", fontweight="bold", y=0.98
    )

    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    axes = [
        fig.add_subplot(gs[0, 0]),   # reward
        fig.add_subplot(gs[0, 1]),   # speed
        fig.add_subplot(gs[0, 2]),   # collisions per episode
        fig.add_subplot(gs[1, 0]),   # collision rate per 1000 km
        fig.add_subplot(gs[1, 1]),   # lambda
        fig.add_subplot(gs[1, 2]),   # speed vs collision scatter
    ]

    def style_ax(ax, title, xlabel="Episode", ylabel=""):
        ax.set_facecolor("#161B22")
        ax.set_title(title, color="white", fontsize=12, fontweight="bold", pad=8)
        ax.set_xlabel(xlabel, color="#8B949E", fontsize=9)
        ax.set_ylabel(ylabel, color="#8B949E", fontsize=9)
        ax.tick_params(colors="#8B949E", labelsize=8)
        for spine in ax.spines.values():
            spine.set_edgecolor("#30363D")

    ep = df["episode"].values

    # ── 1. Episode Reward ──
    ax = axes[0]
    style_ax(ax, "Episode Reward", ylabel="Total Reward")
    col = "train/episode_reward"
    if col in df:
        raw = df[col].values
        ax.plot(ep, raw, alpha=0.25, color=COLORS["reward"], linewidth=0.8)
        s = smooth(raw)
        ax.plot(ep[len(ep)-len(s):], s, color=COLORS["reward"], linewidth=2, label="Smoothed")
        ax.legend(fontsize=8, labelcolor="white", facecolor="#161B22")

    # ── 2. Mean Speed ──
    ax = axes[1]
    style_ax(ax, "Mean Speed (m/s)", ylabel="Speed (m/s)")
    col = "train/mean_speed"
    if col in df:
        raw = df[col].values
        ax.plot(ep, raw, alpha=0.25, color=COLORS["speed"], linewidth=0.8)
        s = smooth(raw)
        ax.plot(ep[len(ep)-len(s):], s, color=COLORS["speed"], linewidth=2)
        ax.axhline(25.0, color=COLORS["threshold"], linestyle="--", linewidth=1, label="Target (25 m/s)")
        ax.legend(fontsize=8, labelcolor="white", facecolor="#161B22")

    # ── 3. Collisions per Episode ──
    ax = axes[2]
    style_ax(ax, "Collisions per Episode", ylabel="Count")
    col = "train/collisions"
    if col in df:
        ax.bar(ep, df[col].values, color=COLORS["collision"], alpha=0.5, width=1.0)
        s = smooth(df[col].values)
        ax.plot(ep[len(ep)-len(s):], s, color=COLORS["collision"], linewidth=2, label="Smoothed")
        ax.legend(fontsize=8, labelcolor="white", facecolor="#161B22")

    # ── 4. Collision Rate per 1000 km ──
    ax = axes[3]
    style_ax(ax, "Collision Rate / 1000 km", ylabel="Rate")
    col = "safety/rolling_collision_rate_per_1000km"
    if col in df:
        raw = df[col].values
        ax.plot(ep, raw, alpha=0.3, color=COLORS["collision"], linewidth=0.8)
        s = smooth(raw)
        ax.plot(ep[len(ep)-len(s):], s, color=COLORS["collision"], linewidth=2, label="Rolling rate")
        threshold = SAFETY_CONFIG["collision_threshold_per_1000km"]
        ax.axhline(threshold, color=COLORS["threshold"], linestyle="--",
                   linewidth=1.5, label=f"Threshold ({threshold})")
        ax.fill_between(
            ep[len(ep)-len(s):], s, threshold,
            where=(s > threshold), alpha=0.15, color=COLORS["collision"]
        )
        ax.legend(fontsize=8, labelcolor="white", facecolor="#161B22")

    # ── 5. Lagrange Lambda ──
    ax = axes[4]
    style_ax(ax, "Lagrange Multiplier λ", ylabel="λ value")
    col = "lambda_"
    if col in df:
        raw = df[col].values
        ax.plot(ep, raw, color=COLORS["lambda"], linewidth=1.5)
        ax.axhline(0.0, color="#8B949E", linestyle=":", linewidth=0.8)

    # ── 6. Speed vs Collision Scatter ──
    ax = axes[5]
    style_ax(ax, "Speed–Safety Tradeoff", xlabel="Mean Speed (m/s)", ylabel="Collision Rate/1000km")
    sc_col = "safety/rolling_collision_rate_per_1000km"
    sp_col = "train/mean_speed"
    if sc_col in df and sp_col in df:
        window = 50
        x = df[sp_col].rolling(window).mean().dropna().values
        y = df[sc_col].rolling(window).mean().dropna().values
        color_vals = np.linspace(0, 1, len(x))
        sc = ax.scatter(x, y, c=color_vals, cmap="plasma", s=8, alpha=0.7)
        cbar = fig.colorbar(sc, ax=ax, fraction=0.046)
        cbar.ax.tick_params(colors="#8B949E", labelsize=7)
        cbar.set_label("Training progress ->", color="#8B949E", fontsize=8)
        ax.axhline(SAFETY_CONFIG["collision_threshold_per_1000km"],
                   color=COLORS["threshold"], linestyle="--", linewidth=1)

    out_path = os.path.join(save_dir, "training_dashboard.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print("[Visualize] Dashboard saved -> " + out_path)
    return out_path


def plot_evaluation_results(eval_csv: str, save_dir: str = "logs"):
    df = pd.read_csv(eval_csv)
    os.makedirs(save_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor="#0D1117")
    fig.suptitle("Evaluation Results", color="white", fontsize=16, fontweight="bold")

    def style_ax(ax, title, xlabel="", ylabel=""):
        ax.set_facecolor("#161B22")
        ax.set_title(title, color="white", fontsize=11)
        ax.set_xlabel(xlabel, color="#8B949E", fontsize=9)
        ax.set_ylabel(ylabel, color="#8B949E", fontsize=9)
        ax.tick_params(colors="#8B949E")
        for sp in ax.spines.values():
            sp.set_edgecolor("#30363D")

    # Reward distribution
    ax = axes[0]
    style_ax(ax, "Reward Distribution", ylabel="Reward")
    ax.bar(df["episode"], df["reward"], color=COLORS["reward"], alpha=0.75)
    ax.axhline(df["reward"].mean(), color="white", linestyle="--", linewidth=1,
               label=f"Mean: {df['reward'].mean():.2f}")
    ax.legend(fontsize=9, labelcolor="white", facecolor="#161B22")

    # Speed distribution
    ax = axes[1]
    style_ax(ax, "Speed Distribution", ylabel="Speed (km/h)")
    ax.bar(df["episode"], df["mean_speed_kph"], color=COLORS["speed"], alpha=0.75)
    ax.axhline(df["mean_speed_kph"].mean(), color="white", linestyle="--", linewidth=1,
               label=f"Mean: {df['mean_speed_kph'].mean():.1f} km/h")
    ax.legend(fontsize=9, labelcolor="white", facecolor="#161B22")

    # Collision count
    ax = axes[2]
    style_ax(ax, "Collisions per Episode", ylabel="Collisions")
    ax.bar(df["episode"], df["collisions"], color=COLORS["collision"], alpha=0.75)

    out_path = os.path.join(save_dir, "evaluation_results.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print("[Visualize] Evaluation chart saved -> " + out_path)
    return out_path


def render_episode(checkpoint: str = "best.pt"):
    """Render one live episode. Requires a display."""
    try:
        import pygame  # noqa: F401
    except ImportError:
        print("[Visualize] pygame not found. Cannot render live episode.")
        return

    from agents.mappo_agent import MAPPOAgent
    from environment.highway_env_wrapper import HighwayMultiAgentEnv
    import os

    agent = MAPPOAgent()
    ckpt_path = os.path.join(TRAIN_CONFIG["checkpoint_dir"], checkpoint)
    if os.path.exists(ckpt_path):
        agent.load(ckpt_path)

    env = HighwayMultiAgentEnv(render_mode="human")
    obs_list, _ = env.reset()
    hidden = [None] * 4
    done   = False

    print("[Visualize] Rendering live episode... (close window to stop)")
    while not done:
        actions, _, hidden, _ = agent.select_actions(obs_list, hidden, deterministic=True)
        obs_list, _, dones, truncs, _ = env.step(actions)
        env.render()
        done = all(dones) or all(truncs)

    env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default=None, help="Path to training CSV log")
    p.add_argument("--eval-csv", default=None, help="Path to evaluation CSV")
    p.add_argument("--render", action="store_true", help="Render live episode")
    p.add_argument("--checkpoint", default="best.pt")
    args = p.parse_args()

    if args.render:
        render_episode(args.checkpoint)
    else:
        csv_path = args.csv or find_latest_csv(TRAIN_CONFIG["log_dir"])
        if csv_path:
            plot_training_curves(csv_path)
        else:
            print("[Visualize] No training CSV found. Run training first.")

        if args.eval_csv and os.path.exists(args.eval_csv):
            plot_evaluation_results(args.eval_csv)
