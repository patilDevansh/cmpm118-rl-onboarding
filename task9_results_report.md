# Task 9: RL testing framework

The one-command testing framework, `benchmark.py`, runs PPO and DQN in sequence, captures logs, collects training episode rewards, and generates a CSV summary and comparison graph. The refined profile runs 20 PPO updates of 2,048 steps (40,960 steps) and a 50,000-step DQN run with epsilon decay of 20,000 steps. The DQN profile uses the Task 8 refinement.

The completed refined-profile run produced 40 PPO training episodes with mean reward -69.12 and 52 DQN training episodes with mean reward -46.80. These are training rewards from one run per method, not independent evaluations. PPO used continuous actions while DQN used discrete actions, and their step budgets differ, so the numbers do not establish which algorithm is better. Multiple seeds, matched budgets and action spaces, and held-out evaluations would be needed for a controlled comparison.

Code and data: https://github.com/patilDevansh/cmpm118-rl-onboarding

Graph: https://github.com/patilDevansh/cmpm118-rl-onboarding/blob/main/task9_full_comparison.png
