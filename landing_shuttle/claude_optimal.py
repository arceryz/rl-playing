"""
Q-learning on LunarLander-v3, tuned for the best result within 5000 episodes.

Run:  python claude_optimal.py
Trains, shows the training plots, then shows the learned policy in a window
(close it or press X to stop).

Everything here is plain Q-learning: the update is
	Q(s, a) <- Q(s, a) + alpha * (r + gamma * max_a' Q(s', a') - Q(s, a))
The tricks are all in *how* states are represented and how training is run:

1. Tile coding instead of one grid. Several coarse grids ("tilings"), each
   shifted by a fraction of a cell, are laid over the state space. A state
   activates one cell per tiling and its value is the sum of those cells.
   Neighbouring states share most cells, so what is learned in one state
   carries over to similar states (generalization), while the overlap of the
   shifted grids still gives a fine resolution. This is the classic way to do
   Q-learning on continuous states (Sutton & Barto, ch. 10).
2. Action repeat: each chosen action is held for a few physics steps, so an
   episode has fewer decisions and rewards propagate back faster.
3. Schedules: epsilon and the step size both decay over the run.
4. Keeping the best: the weights with the best 100-episode average reward
   during training are kept, because Q-learning can drift late in a run.
"""

import argparse
import time

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import pygame

# --- Settings ---------------------------------------------------------------

MAX_EPISODES = 5000

# Observation ranges to tile (values outside are clipped to the edge).
# x, y, vx, vy, angle, angular velocity. The two leg contacts are 0/1 flags.
OBS_LOW = np.array([-1.0, -0.1, -1.5, -1.5, -1.0, -1.5])
OBS_HIGH = np.array([1.0, 1.5, 1.5, 0.5, 1.0, 1.5])
# Tuned over ~60 runs of 5000 episodes. Surprisingly coarse tiles work best:
# 3 per dimension (with 16 shifted tilings) beat 4, 5, 6 and 8, because each
# update then generalizes over a large region and learning is much faster.
TILES_PER_DIM = np.array([3, 3, 3, 3, 3, 3])
NUM_TILINGS = 16

ACTION_REPEAT = 3
GAMMA = 0.995

ALPHA_START = 0.5  # step size, divided over the tilings
ALPHA_END = 0.1
# Full exploration at the start matters: starting at 0.5 often got stuck in a
# "hover until the time runs out" policy instead of learning to land.
EPSILON_START = 1.0
EPSILON_END = 0.0
EXPLORE_FRACTION = 0.8  # part of the run over which epsilon and alpha decay

MOVING_AVERAGE = 100
EVAL_EPISODES = 100  # greedy test episodes after training (no learning)


# --- Tile coding --------------------------------------------------------------


class TileCoder:
	"""Maps an 8-dim LunarLander observation to one table row per tiling."""

	def __init__(self):
		dims = len(TILES_PER_DIM)
		# Each tiling is shifted by a different fraction of a tile in every
		# dimension. Odd multipliers (1, 3, 5, ...) spread the shifts evenly
		# and avoid tilings lining up along diagonals.
		multipliers = 2 * np.arange(dims) + 1
		self.offsets = (np.arange(NUM_TILINGS)[:, None] * multipliers / NUM_TILINGS) % 1.0

		# A shifted tiling needs one extra tile per dimension to cover the range.
		sizes = np.append(TILES_PER_DIM + 1, [2, 2])  # + two leg flags
		self.strides = np.cumprod(np.append(1, sizes[:-1]))
		self.rows_per_tiling = int(np.prod(sizes))
		self.tiling_base = np.arange(NUM_TILINGS) * self.rows_per_tiling
		self.num_rows = NUM_TILINGS * self.rows_per_tiling

	def rows(self, obs):
		scaled = (np.clip(obs[:6], OBS_LOW, OBS_HIGH) - OBS_LOW) / (OBS_HIGH - OBS_LOW)
		coords = (scaled * TILES_PER_DIM + self.offsets).astype(np.int64)
		legs = (obs[6:] > 0.5).astype(np.int64)
		flat = coords @ self.strides[:6] + legs @ self.strides[6:]
		return flat + self.tiling_base


# --- Agent --------------------------------------------------------------------


class TileQLearningAgent:
	def __init__(self, n_actions, rng):
		self.coder = TileCoder()
		self.n_actions = n_actions
		self.rng = rng
		self.weights = np.zeros((self.coder.num_rows, n_actions), dtype=np.float32)
		self.epsilon = EPSILON_START
		self.alpha = ALPHA_START

	def q_values(self, rows):
		return self.weights[rows].sum(axis=0)

	def act(self, rows, greedy=False):
		if not greedy and self.rng.random() < self.epsilon:
			return int(self.rng.integers(self.n_actions))
		q = self.q_values(rows)
		return int(self.rng.choice(np.flatnonzero(q == q.max())))

	def learn(self, rows, action, reward, next_rows, terminated):
		target = reward
		if not terminated:  # a time-limit cut is not a real end: still bootstrap
			target += GAMMA * self.q_values(next_rows).max()
		error = target - self.weights[rows, action].sum()
		# Spread the step over the tilings so alpha means the same for any count.
		self.weights[rows, action] += (self.alpha / NUM_TILINGS) * error

	def set_schedule(self, episode, num_episodes):
		progress = min(1.0, episode / (EXPLORE_FRACTION * num_episodes))
		self.epsilon = EPSILON_START + (EPSILON_END - EPSILON_START) * progress
		self.alpha = ALPHA_START + (ALPHA_END - ALPHA_START) * progress


# --- Running episodes ---------------------------------------------------------


def step_repeated(env, action):
	"""Hold an action for ACTION_REPEAT env steps and sum the rewards."""
	total = 0.0
	for _ in range(ACTION_REPEAT):
		obs, reward, terminated, truncated, _ = env.step(action)
		total += float(reward)
		if terminated or truncated:
			break
	return obs, total, terminated, truncated


def run_episode(env, agent, learn, greedy=False, check_quit=False):
	"""Returns the episode's total reward, or None if the window was closed."""
	obs, _ = env.reset()
	rows = agent.coder.rows(obs)
	total = 0.0
	while True:
		if check_quit and quit_requested():
			return None
		action = agent.act(rows, greedy=greedy)
		obs, reward, terminated, truncated = step_repeated(env, action)
		next_rows = agent.coder.rows(obs)
		if learn:
			agent.learn(rows, action, reward, next_rows, terminated)
		rows = next_rows
		total += reward
		if terminated or truncated:
			return total


def quit_requested():
	# Keep the plot window responsive while the viewer runs.
	if plt.get_fignums():
		plt.gcf().canvas.flush_events()
	for event in pygame.event.get():
		if event.type == pygame.QUIT or (
			event.type == pygame.KEYDOWN and event.key == pygame.K_x
		):
			return True
	return False


def moving_average(values, n):
	values = np.asarray(values, dtype=float)
	cumsum = np.cumsum(np.insert(values, 0, 0.0))
	out = np.empty_like(values)
	for i in range(len(values)):
		start = max(0, i + 1 - n)
		out[i] = (cumsum[i + 1] - cumsum[start]) / (i + 1 - start)
	return out


# --- Main ---------------------------------------------------------------------


def train(num_episodes, seed):
	rng = np.random.default_rng(seed)
	env = gym.make("LunarLander-v3")
	env.reset(seed=seed)
	assert isinstance(env.action_space, gym.spaces.Discrete)
	agent = TileQLearningAgent(int(env.action_space.n), rng)

	rewards, epsilons = [], []
	best_average, best_weights, best_episode = -np.inf, agent.weights.copy(), 0
	start = time.time()

	for episode in range(num_episodes):
		agent.set_schedule(episode, num_episodes)
		rewards.append(run_episode(env, agent, learn=True))
		epsilons.append(agent.epsilon)

		# Keep the weights with the best recent average (checked every 25
		# episodes, once epsilon is low enough that rewards reflect the policy).
		if (
			episode + 1 >= MOVING_AVERAGE
			and (episode + 1) % 25 == 0
			and agent.epsilon <= 0.1
		):
			average = float(np.mean(rewards[-MOVING_AVERAGE:]))
			if average > best_average:
				best_average, best_episode = average, episode + 1
				best_weights = agent.weights.copy()

		if (episode + 1) % 100 == 0:
			print(
				f"Episode {episode + 1:5d}/{num_episodes}  "
				f"avg reward (last {MOVING_AVERAGE}) {np.mean(rewards[-MOVING_AVERAGE:]):7.1f}  "
				f"epsilon {agent.epsilon:.3f}  alpha {agent.alpha:.3f}  "
				f"{time.time() - start:5.0f}s",
				flush=True,
			)

	env.close()
	if best_average > -np.inf:
		agent.weights = best_weights
		print(f"Using the weights from episode {best_episode} (avg {best_average:.1f})")
	return agent, rewards, epsilons


def evaluate(agent, num_episodes, seed):
	env = gym.make("LunarLander-v3")
	env.reset(seed=seed + 1)
	scores = [run_episode(env, agent, learn=False, greedy=True) for _ in range(num_episodes)]
	env.close()
	return np.array(scores, dtype=float)


def plot(rewards, epsilons, scores, block):
	fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), width_ratios=[2, 1])
	fig.suptitle("Q-learning with tile coding on LunarLander-v3")

	episodes = np.arange(1, len(rewards) + 1)
	ax1.plot(episodes, rewards, color="tab:blue", alpha=0.25, linewidth=0.8, label="episode reward")
	ax1.plot(episodes, moving_average(rewards, MOVING_AVERAGE), color="tab:blue", label=f"{MOVING_AVERAGE}-episode average")
	ax1.axhline(200, color="tab:green", linestyle="--", linewidth=1, label="solved (200)")
	ax1.set_xlabel("Episode")
	ax1.set_ylabel("Total reward")
	ax1.set_ylim(-400, 330)
	ax1.grid(alpha=0.3)
	eps_axis = ax1.twinx()
	eps_axis.plot(episodes, epsilons, color="tab:orange", linewidth=1, label="epsilon")
	eps_axis.set_ylabel("Epsilon", color="tab:orange")
	eps_axis.set_ylim(0, 1)
	lines = ax1.get_legend_handles_labels()
	eps_lines = eps_axis.get_legend_handles_labels()
	ax1.legend(lines[0] + eps_lines[0], lines[1] + eps_lines[1], loc="lower right")
	ax1.set_title("Training")

	ax2.hist(scores, bins=20, color="tab:blue", alpha=0.8)
	ax2.axvline(scores.mean(), color="black", linewidth=1.5, label=f"mean {scores.mean():.1f}")
	ax2.axvline(200, color="tab:green", linestyle="--", linewidth=1, label="solved (200)")
	ax2.set_xlabel("Total reward")
	ax2.set_ylabel("Episodes")
	ax2.set_title(f"Greedy policy, {len(scores)} test episodes")
	ax2.legend()

	fig.tight_layout()
	plt.show(block=block)
	if not block:
		plt.pause(0.1)  # draw once before the viewer takes over


def view(agent):
	env = gym.make("LunarLander-v3", render_mode="human")
	env.reset()
	print("Showing the learned policy. Close the window or press X to stop.")
	while (score := run_episode(env, agent, learn=False, greedy=True, check_quit=True)) is not None:
		print(f"  episode reward {score:7.1f}")
	env.close()


def main():
	parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
	parser.add_argument("--episodes", type=int, default=MAX_EPISODES, help="training episodes (max %(default)s)")
	parser.add_argument("--seed", type=int, default=0)
	parser.add_argument("--no-view", action="store_true", help="skip the plots and the viewer")
	args = parser.parse_args()
	if not 0 < args.episodes <= MAX_EPISODES:
		parser.error(f"--episodes must be between 1 and {MAX_EPISODES}")

	agent, rewards, epsilons = train(args.episodes, args.seed)
	scores = evaluate(agent, EVAL_EPISODES, args.seed)
	print(
		f"Greedy test over {EVAL_EPISODES} episodes: mean {scores.mean():.1f}, "
		f"median {np.median(scores):.1f}, landed (>= 200) {np.mean(scores >= 200):.0%}"
	)

	if args.no_view:
		return
	plot(rewards, epsilons, scores, block=False)
	view(agent)
	if plt.get_fignums():
		plt.show()  # keep the plots open after the viewer is closed


if __name__ == "__main__":
	main()
