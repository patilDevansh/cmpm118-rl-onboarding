# CMPM 118 - reinforcement learning experiments

This repository contains simulated-driving experiments, from-scratch PPO and DQN implementations, a benchmark runner, measured results, and a standalone technical report. CarRacing-v3 is the main common environment; the brief CARLA Gym SAC run was a pipeline check and is not directly comparable to CarRacing.

## Reproduce

Create a Python environment and install the packages in `requirements.txt`, plus PyTorch if it is not already installed. Box2D may require SWIG and a C++ compiler. A working Gymnasium/Box2D installation and, for accelerated runs, a compatible GPU and PyTorch installation are needed.

```sh
python benchmark.py --profile smoke --output artifacts/smoke
python benchmark.py --profile baseline --output artifacts/baseline
python benchmark.py --profile refined --output artifacts/refined
```

The runner executes the PPO and DQN jobs in sequence, writes logs and training-episode reward CSVs and model files, and creates a summary CSV and comparison plot. The baseline and refined DQN profiles both use 50,000 steps; the refined profile uses a faster epsilon-decay schedule. The smoke profile is a pipeline test, not a meaningful performance ranking. PPO uses continuous actions and DQN uses discrete actions, so even longer runs do not give a controlled algorithm comparison.

Individual runs can be started with `python ppo_from_scratch.py --updates 50 --steps 2048` or `python dqn_from_scratch.py --steps 50000 --epsilon-decay 20000 --seed 17`. Headless deployments may need `SDL_VIDEODRIVER=dummy`.

## Results

- `RESULTS.md` and `ppo_reward_curve.png`: Stable Baselines3 PPO and brief CARLA Gym pipeline results.
- `task6_results_report.md` and `task6_reward_curve.png`: PPO from scratch (102,400 steps).
- `task7_results_report.md` and `task7_reward_curve.png`: DQN baseline (50,000 steps).
- `task8_results_report.md` and `task8_comparison.png`: DQN refinement and baseline. Only one run was completed for each; the random-seeding conditions differ and no causal claim is warranted.
- `task9_summary.csv` and `task9_comparison.png`: two-episode-per-agent smoke validation.
- `cmpm118_final_technical_report.pdf`: technical narrative, results, limitations, and plots.

Training rewards and independent evaluation rewards measure different things. One seed or a handful of episodes does not establish statistical performance. Future comparisons should match action spaces and budgets, use multiple paired seeds, and report held-out evaluation results.
