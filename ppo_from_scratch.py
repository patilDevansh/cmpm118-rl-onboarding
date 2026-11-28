"""A compact PPO implementation for continuous-control CarRacing-v3.

This code intentionally does not use Stable-Baselines3. It implements the
rollout buffer, generalized advantage estimation, clipped PPO objective, value
loss, and entropy bonus directly with PyTorch.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path

import gymnasium as gym
os.environ.setdefault("MPLCONFIGDIR", str(Path.cwd() / ".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal


def frame(obs: np.ndarray) -> np.ndarray:
    """Convert RGB pixels to a small, channels-first float tensor."""
    gray = obs.mean(axis=2, dtype=np.float32)[::4, ::4] / 255.0
    return gray[None, :, :]


class ActorCritic(nn.Module):
    def __init__(self, action_dim: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 5, stride=2), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2), nn.ReLU(), nn.Flatten(),
        )
        with torch.no_grad():
            size = self.encoder(torch.zeros(1, 1, 24, 24)).shape[1]
        self.body = nn.Sequential(nn.Linear(size, 128), nn.ReLU())
        self.mean = nn.Linear(128, action_dim)
        self.log_std = nn.Parameter(torch.full((action_dim,), -0.5))
        self.value = nn.Linear(128, 1)

    def forward(self, x: torch.Tensor):
        z = self.body(self.encoder(x))
        return self.mean(z), self.value(z).squeeze(-1)

    def distribution(self, x: torch.Tensor) -> Normal:
        mean, _ = self(x)
        return Normal(mean, self.log_std.exp().expand_as(mean))


@dataclass
class Transition:
    state: np.ndarray
    action: np.ndarray
    log_prob: float
    reward: float
    done: bool
    value: float


def plot(rewards: list[float], path: Path) -> None:
    plt.figure(figsize=(8, 4))
    plt.plot(rewards, label="episode reward")
    if len(rewards) >= 10:
        kernel = np.ones(10) / 10
        plt.plot(np.convolve(rewards, kernel, mode="valid"), label="10-episode mean")
    plt.xlabel("Episode"); plt.ylabel("Reward"); plt.title("PPO from scratch on CarRacing-v3")
    plt.legend(); plt.grid(alpha=.25); plt.tight_layout(); plt.savefig(path, dpi=180)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--updates", type=int, default=50)
    p.add_argument("--steps", type=int, default=2048)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--output", type=Path, default=Path("artifacts/task6_ppo"))
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    env = gym.make("CarRacing-v3", continuous=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ActorCritic(int(np.prod(env.action_space.shape))).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    state, _ = env.reset(seed=17)
    state = frame(state)
    episode_reward, rewards = 0.0, []

    for update in range(args.updates):
        buffer: list[Transition] = []
        for _ in range(args.steps):
            x = torch.as_tensor(state[None], dtype=torch.float32, device=device)
            with torch.no_grad():
                dist = model.distribution(x)
                action = dist.sample()
                log_prob = dist.log_prob(action).sum(-1)
                _, value = model(x)
            env_action = np.clip(action.cpu().numpy()[0], env.action_space.low, env.action_space.high)
            nxt, reward, terminated, truncated, _ = env.step(env_action)
            done = terminated or truncated
            # PPO must evaluate the same sampled action used for old_log_prob.
            # The environment receives the clipped action separately.
            buffer.append(Transition(state, action.cpu().numpy()[0], float(log_prob), reward, done, float(value)))
            state, episode_reward = frame(nxt), episode_reward + reward
            if done:
                rewards.append(episode_reward)
                state, _ = env.reset()
                state, episode_reward = frame(state), 0.0

        with torch.no_grad():
            _, bootstrap = model(torch.as_tensor(state[None], dtype=torch.float32, device=device))
        advantages, returns, gae = [], [], 0.0
        next_value = float(bootstrap)
        for item in reversed(buffer):
            mask = 1.0 - float(item.done)
            delta = item.reward + .99 * next_value * mask - item.value
            gae = delta + .99 * .95 * mask * gae
            advantages.append(gae); returns.append(gae + item.value)
            next_value = item.value
        advantages = torch.tensor(advantages[::-1], dtype=torch.float32, device=device)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        returns = torch.tensor(returns[::-1], dtype=torch.float32, device=device)
        states = torch.tensor(np.stack([x.state for x in buffer]), dtype=torch.float32, device=device)
        actions = torch.tensor(np.stack([x.action for x in buffer]), dtype=torch.float32, device=device)
        old_log_probs = torch.tensor([x.log_prob for x in buffer], dtype=torch.float32, device=device)
        for _ in range(args.epochs):
            dist = model.distribution(states)
            log_probs = dist.log_prob(actions).sum(-1)
            ratio = (log_probs - old_log_probs).exp()
            clipped = ratio.clamp(.8, 1.2) * advantages
            _, values = model(states)
            loss = -torch.minimum(ratio * advantages, clipped).mean() + .5 * (returns - values).pow(2).mean() - .01 * dist.entropy().sum(-1).mean()
            optimizer.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), .5); optimizer.step()
        print(f"update={update + 1} episodes={len(rewards)} mean10={np.mean(rewards[-10:]) if rewards else float('nan'):.2f}")
    torch.save(model.state_dict(), args.output / "ppo_from_scratch.pt")
    np.savetxt(args.output / "episode_rewards.csv", np.asarray(rewards), delimiter=",")
    plot(rewards, args.output / "reward_curve.png")


if __name__ == "__main__":
    main()
