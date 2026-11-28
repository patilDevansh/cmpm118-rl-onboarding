"""Summarize two DQN training-reward files and plot their episode curves."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("refined", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for label, path in (("Baseline (decay 50,000)", args.baseline),
                        ("Refined (decay 20,000)", args.refined)):
        rewards = np.atleast_1d(np.loadtxt(path, delimiter=","))
        if not len(rewards) or not np.isfinite(rewards).all():
            raise ValueError(f"No valid reward data in {path}")
        print(f"{label}: episodes={len(rewards)} mean={rewards.mean():.2f} "
              f"first10={rewards[:10].mean():.2f} last10={rewards[-10:].mean():.2f}")
        plt.plot(np.arange(1, len(rewards) + 1), rewards, label=label, alpha=.8)
    plt.xlabel("Training episode")
    plt.ylabel("Episode reward")
    plt.title("CarRacing DQN training rewards (one run each)")
    plt.legend()
    plt.grid(alpha=.25)
    plt.tight_layout()
    plt.savefig(args.output, dpi=180)


if __name__ == "__main__":
    main()
