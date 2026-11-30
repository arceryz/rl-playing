import gymnasium as gym
import pygame
from agents import *

# Initialise the environment
env = gym.make("LunarLander-v3", render_mode="human")

# Reset the environment to generate the first observation
observation, info = env.reset(seed=42)
running = True

agent = ManualAgent()

while True:
	# Quit when the window's close button (X) or the X key is pressed.
	for event in pygame.event.get():
		if (
			event.type == pygame.QUIT
			or event.type == pygame.KEYDOWN
			and event.key == pygame.K_x
		):
			running = False
	if not running:
		break

	action = agent.get_action(observation)

	# step (transition) through the environment with the action
	# receiving the next observation, reward and if the episode has terminated or truncated
	observation, reward, terminated, truncated, info = env.step(action)

	# If the episode has ended then we can reset to start a new episode
	if terminated or truncated:
		observation, info = env.reset()

env.close()
