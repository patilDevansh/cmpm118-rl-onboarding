# Task 8: DQN refinement

I refined the Task 7 DQN by reducing the epsilon-greedy exploration decay from 50,000 to 20,000 environment steps while retaining the 50,000-step training budget, discrete CarRacing-v3 environment, network, replay, optimizer, and target-update settings. Faster decay shifts the agent toward exploiting its learned Q-values earlier. The refinement used seed 17 for the environment, Python, NumPy, and PyTorch; the baseline did not explicitly seed Python or PyTorch.

The baseline completed 50 training episodes with mean reward -51.09; its first ten and final ten episodes averaged -53.50 and -66.68. The refined run completed 52 training episodes with mean reward -28.33; the first ten and final ten averaged -53.21 and -4.89. In this pair of runs, the refined training rewards were higher, particularly in the final ten episodes. This does not prove that faster decay caused the difference: random-seeding conditions also differed, there was only one run per setting, and these were training rewards rather than separate evaluation episodes. Repeated paired seeds with a fixed evaluation policy are needed for a stronger conclusion.

Comparison graph: https://github.com/patilDevansh/cmpm118-rl-onboarding/blob/main/task8_comparison.png

Code and reward data: https://github.com/patilDevansh/cmpm118-rl-onboarding
