# Task 7: DQN from scratch on CarRacing

I implemented the core Deep Q-Network approach from Mnih et al. (2013) in PyTorch and applied it to Gymnasium CarRacing-v3 with its five discrete actions. The agent uses a convolutional Q-network, epsilon-greedy exploration, a replay buffer, a target network updated every 2,000 steps, a discount factor of 0.99, and Huber loss. The observation is converted to grayscale and downsampled. The target network stabilizes the bootstrapped value targets, and replay allows experience to be reused across updates.

A 50,000-step training run completed 50 episodes. Mean training episode reward was -51.09; the first ten episodes averaged -53.50 and the final ten averaged -66.68. The learning curve does not show improvement over this single run. Episode rewards are training outcomes, not independent policy evaluation, and this baseline did not explicitly seed Python and PyTorch random number generators. Multiple seeded runs and held-out evaluations are needed to draw reliable conclusions. Like the PPO implementation, the code treats both truncation and termination as terminal, which can affect the value target.

Code: https://github.com/patilDevansh/cmpm118-rl-onboarding

Training graph: https://github.com/patilDevansh/cmpm118-rl-onboarding/blob/main/task7_reward_curve.png

Reference: Mnih et al., *Playing Atari with Deep Reinforcement Learning* (2013), https://arxiv.org/abs/1312.5602.
