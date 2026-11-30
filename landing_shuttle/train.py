import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
from agents import *

num_episodes = 100
episode_total_rewards = np.zeros(num_episodes)

env = gym.make("LunarLander-v3")
observation, info = env.reset(seed=42)
agent = LunarLanderV3_ManualAgent()

for i in range(num_episodes):
	total_reward = 0.0
	while True:
		action = agent.get_action(observation)
		observation, reward, terminated, truncated, info = env.step(action)
		total_reward += float(reward)

		if terminated or truncated:
			observation, info = env.reset()
			episode_total_rewards[i] = total_reward
			break
	print(f"Episode {i}/{num_episodes}")

env.close()

# Plotting
plt.plot(range(num_episodes), episode_total_rewards)
plt.show()
