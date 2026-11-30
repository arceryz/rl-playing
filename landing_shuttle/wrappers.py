import gymnasium as gym
import numpy as np

# (low, high) range to bin for each continuous variable. These cover what the
# lander actually reaches in practice; the env's own bounds (e.g. +-10 for
# velocities) are so wide that nearly all observations would share a few bins.
# Values outside a range fall into the outermost bin on that side.
CONTINUOUS_RANGES = [
	(-1.0, 1.0),  # x
	(-0.2, 1.6),  # y
	(-1.5, 1.5),  # vx
	(-1.5, 0.5),  # vy
	(-1.0, 1.0),  # angle
	(-1.0, 1.0),  # angular velocity
]


class DiscretizeLander(gym.ObservationWrapper):
	"""Turns LunarLander's continuous observation into a tuple of bin indices."""

	def __init__(self, env, num_bins=20):
		super().__init__(env)
		# Interior bin edges per dimension: num_bins - 1 evenly spaced edges
		# give num_bins bins. Leg contacts are 0/1, so one edge at 0.5 splits them.
		self.edges = [
			np.linspace(low, high, num_bins + 1)[1:-1]
			for low, high in CONTINUOUS_RANGES
		]
		self.edges += [np.array([0.5]), np.array([0.5])]
		self.observation_space = gym.spaces.MultiDiscrete(
			[len(e) + 1 for e in self.edges]
		)

	def observation(self, observation):
		# A tuple so it can be used as a dictionary key.
		return tuple(
			int(np.digitize(o, e)) for o, e in zip(observation, self.edges)
		)


class ActionRepeat(gym.Wrapper):
	"""Repeats every action for `repeat` env steps and sums the rewards, so the
	agent makes fewer decisions per episode and rewards propagate faster."""

	def __init__(self, env, repeat):
		super().__init__(env)
		self.repeat = repeat

	def step(self, action):
		total_reward = 0.0
		for _ in range(self.repeat):
			observation, reward, terminated, truncated, info = self.env.step(action)
			total_reward += float(reward)
			if terminated or truncated:
				break
		return observation, total_reward, terminated, truncated, info
