"""DQN with replay and a target network for discrete CarRacing-v3."""
from __future__ import annotations

import argparse
from collections import deque
import os
from pathlib import Path
import random

import gymnasium as gym
os.environ.setdefault("MPLCONFIGDIR", str(Path.cwd() / ".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn


def encode(x: np.ndarray) -> np.ndarray:
    return (x.mean(axis=2, dtype=np.float32)[::4, ::4] / 255.0)[None]


class QNet(nn.Module):
    def __init__(self, actions: int):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(1, 16, 5, 2), nn.ReLU(), nn.Conv2d(16, 32, 3, 2), nn.ReLU(), nn.Flatten(), nn.Linear(512, 128), nn.ReLU(), nn.Linear(128, actions))
    def forward(self, x): return self.net(x)


class IntegralFloatDiscrete(gym.spaces.Discrete):
    """Compatibility shim for Gymnasium 1.0 CarRacing's float cast in step."""
    def contains(self, x):
        if isinstance(x, (float, np.floating)) and np.isfinite(x) and float(x).is_integer():
            x = int(x)
        return super().contains(x)


def main() -> None:
    p = argparse.ArgumentParser(); p.add_argument("--steps", type=int, default=100_000); p.add_argument("--output", type=Path, default=Path("artifacts/task7_dqn")); p.add_argument("--learning-rate", type=float, default=1e-4); p.add_argument("--epsilon-decay", type=int, default=50_000); p.add_argument("--seed", type=int, default=17); args = p.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True); env = gym.make("CarRacing-v3", continuous=False)
    # Gymnasium 1.0 casts a discrete action to float before validating it.
    # Permit integral floats while retaining the five-action discrete space.
    action_space = IntegralFloatDiscrete(5)
    env.action_space = action_space
    env.unwrapped.action_space = action_space
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    online, target = QNet(5).to(device), QNet(5).to(device); target.load_state_dict(online.state_dict())
    opt, replay = torch.optim.Adam(online.parameters(), lr=args.learning_rate), deque(maxlen=50_000)
    state, _ = env.reset(seed=args.seed); state = encode(state); score = 0.0; scores = []
    for step in range(1, args.steps + 1):
        epsilon = max(.05, 1 - step / args.epsilon_decay)
        action = random.randrange(5) if random.random() < epsilon else int(online(torch.tensor(state[None], device=device)).argmax())
        nxt, reward, terminated, truncated, _ = env.step(np.int64(action))
        done, nxt = terminated or truncated, encode(nxt)
        replay.append((state, action, reward, nxt, done)); state, score = nxt, score + reward
        if done: scores.append(score); state, _ = env.reset(); state, score = encode(state), 0.0
        if len(replay) >= 64:
            batch = random.sample(replay, 64); s, a, r, ns, d = map(np.asarray, zip(*batch))
            s, ns = torch.tensor(s, device=device), torch.tensor(ns, device=device)
            q = online(s).gather(1, torch.tensor(a, device=device).long()[:, None]).squeeze(1)
            with torch.no_grad(): y = torch.tensor(r, device=device, dtype=torch.float32) + .99 * (1 - torch.tensor(d, device=device).float()) * target(ns).max(1).values
            loss = nn.functional.smooth_l1_loss(q, y); opt.zero_grad(); loss.backward(); opt.step()
        if step % 2_000 == 0: target.load_state_dict(online.state_dict())
        if step % 5_000 == 0: print(f"step={step} episodes={len(scores)} mean10={np.mean(scores[-10:]) if scores else float('nan'):.2f}", flush=True)
    torch.save(online.state_dict(), args.output / "dqn_from_scratch.pt")
    np.savetxt(args.output / "episode_rewards.csv", scores, delimiter=",")
    plt.plot(scores); plt.xlabel("Episode"); plt.ylabel("Reward"); plt.title("DQN from scratch on CarRacing-v3"); plt.tight_layout(); plt.savefig(args.output / "reward_curve.png", dpi=180)


if __name__ == "__main__": main()
