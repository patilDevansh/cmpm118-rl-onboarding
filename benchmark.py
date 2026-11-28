"""One-command benchmark runner for Tasks 6–9.

Example: python benchmark.py --profile smoke
Runs the two from-scratch agents, gathers episode reward CSVs, and creates a
comparison plot. Use --profile baseline or refined for longer runs.
"""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import subprocess
import sys

os.environ.setdefault("MPLCONFIGDIR", str(Path.cwd() / ".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROFILES = {
    "smoke": {"ppo_updates": 1, "ppo_steps": 2048, "dqn_steps": 2048, "epsilon_decay": 50_000},
    "baseline": {"ppo_updates": 20, "ppo_steps": 2048, "dqn_steps": 50_000, "epsilon_decay": 50_000},
    "refined": {"ppo_updates": 20, "ppo_steps": 2048, "dqn_steps": 50_000, "epsilon_decay": 20_000},
}


def load_rewards(path: Path) -> np.ndarray:
    if not path.exists() or path.stat().st_size == 0:
        return np.asarray([])
    return np.atleast_1d(np.loadtxt(path, delimiter=","))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=PROFILES, default="smoke")
    parser.add_argument("--output", type=Path, default=Path("artifacts/benchmark"))
    parser.add_argument("--skip-dqn", action="store_true")
    args = parser.parse_args(); cfg = PROFILES[args.profile]
    root = Path(__file__).resolve().parent; args.output = args.output.resolve(); args.output.mkdir(parents=True, exist_ok=True)
    jobs = [("ppo", ["ppo_from_scratch.py", "--updates", str(cfg["ppo_updates"]), "--steps", str(cfg["ppo_steps"]), "--output", str(args.output / "ppo")])]
    if not args.skip_dqn:
        jobs.append(("dqn", ["dqn_from_scratch.py", "--steps", str(cfg["dqn_steps"]), "--epsilon-decay", str(cfg["epsilon_decay"]), "--output", str(args.output / "dqn")]))
    rows = []
    for name, command in jobs:
        run = subprocess.run([sys.executable, *command], cwd=root, text=True, capture_output=True)
        (args.output / f"{name}.log").write_text(run.stdout + run.stderr)
        rewards = load_rewards(args.output / name / "episode_rewards.csv")
        rows.append({"algorithm": name, "status": "ok" if run.returncode == 0 else "failed", "episodes": len(rewards), "mean_reward": float(rewards.mean()) if len(rewards) else float("nan")})
        if len(rewards): plt.plot(rewards, label=name.upper())
    with (args.output / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
    plt.xlabel("Episode"); plt.ylabel("Reward"); plt.title(f"RL benchmark: {args.profile}")
    if plt.gca().has_data():
        plt.legend()
    plt.grid(alpha=.25); plt.tight_layout(); plt.savefig(args.output / "comparison.png", dpi=180)
    if any(row["status"] != "ok" for row in rows):
        raise SystemExit("One or more benchmark runs failed; inspect their logs.")


if __name__ == "__main__": main()
