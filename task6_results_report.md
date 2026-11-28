# Task 6 — PPO from scratch on CarRacing

I implemented Proximal Policy Optimization (PPO) directly in PyTorch and applied it to Gymnasium CarRacing-v3. The implementation uses a convolutional actor-critic network, on-policy rollouts, generalized advantage estimation, a clipped policy objective, value loss and an entropy bonus. The action sent to the environment is clipped to its valid range while the PPO probability ratio uses the original sampled action.

The Nautilus run used an NVIDIA V100, 50 updates of 2,048 steps, four optimization epochs per update, and a 0.2 clip range. It completed 102,400 environment steps and 102 episodes. The mean reward across all episodes was -73.20. The first ten episodes averaged -60.71 and the last ten averaged -71.89. The training curve therefore does not show improvement over this run. These are training episode rewards from one seed, not an independent evaluation or a comparison to the Task 5 Stable Baselines policy.

The weak result warrants further work on action distributions and temporal observations, as well as testing multiple seeds and evaluation episodes. Episode truncation and termination are currently both treated as terminal for bootstrapping, which is a limitation for time-limit truncations.

Code and graph: https://github.com/patilDevansh/cmpm118-rl-onboarding

Reference: Schulman et al., *Proximal Policy Optimization Algorithms* (2017), https://arxiv.org/abs/1707.06347.
