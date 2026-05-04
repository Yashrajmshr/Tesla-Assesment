"""
train.py — Entry point for MAPPO highway training.

Usage:
    python train.py
    python train.py --episodes 1000
    python train.py --device cuda
"""

import argparse
import sys
import os

# Make sure project root is in path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def parse_args():
    p = argparse.ArgumentParser(description="Train MAPPO on multi-agent highway env")
    p.add_argument("--episodes", type=int,  default=None,
                   help="Override total training episodes")
    p.add_argument("--device",   type=str,  default=None,
                   help="Override device: 'cpu' or 'cuda'")
    p.add_argument("--seed",     type=int,  default=None,
                   help="Override random seed")
    p.add_argument("--agents",   type=int,  default=None,
                   help="Override number of controlled vehicles (default: 4)")
    return p.parse_args()


def apply_overrides(args):
    """Apply CLI overrides to the config before importing training modules."""
    from environment import config as cfg
    if args.episodes is not None:
        cfg.TRAIN_CONFIG["total_episodes"] = args.episodes
    if args.device is not None:
        cfg.TRAIN_CONFIG["device"] = args.device
    if args.seed is not None:
        cfg.TRAIN_CONFIG["seed"] = args.seed
    if args.agents is not None:
        n = args.agents
        cfg.ENV_CONFIG["controlled_vehicles"] = n
        cfg.NETWORK_CONFIG["global_state_dim"] = n * cfg.NETWORK_CONFIG["obs_dim"]


def main():
    args = parse_args()
    apply_overrides(args)

    from training.trainer import Trainer
    trainer = Trainer()
    trainer.train()

    # Auto-visualize after training
    print("\n[train.py] Generating training dashboard...")
    try:
        from evaluation.visualize import plot_training_curves, find_latest_csv
        from environment.config import TRAIN_CONFIG
        csv_path = find_latest_csv(TRAIN_CONFIG["log_dir"])
        if csv_path:
            plot_training_curves(csv_path)
            print("[train.py] Dashboard saved to logs/training_dashboard.png")
    except Exception as e:
        print(f"[train.py] Visualization skipped: {e}")


if __name__ == "__main__":
    main()
