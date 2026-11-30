import argparse
from pathlib import Path

import gymnasium as gym
import matplotlib.pyplot as plt
import pygame
from agents import *
from wrappers import ActionRepeat, DiscretizeLander

parser = argparse.ArgumentParser(description="Run an agent on LunarLander-v3.")
parser.add_argument(
	"--train",
	type=int,
	default=0,
	metavar="EPISODES",
	help="train for EPISODES episodes without rendering and plot the rewards",
)
parser.add_argument(
	"--view",
	action="store_true",
	help="after training, watch the agent play in a window until it is closed "
	"(always on without --train)",
)
# Which agent to use (default: the hand-written manual agent).
agent_choice = parser.add_mutually_exclusive_group()
agent_choice.add_argument("--mc", action="store_true", help="use the Monte Carlo agent")
agent_choice.add_argument("--ql", action="store_true", help="use the Q-learning agent")
parser.add_argument(
	"--file",
	type=Path,
	help="file to load the learned tables from (if it exists) and save them to "
	"after training (default: a file in saves/ named after the agent settings)",
)
args = parser.parse_args()

if args.file is not None and not (args.mc or args.ql):
	parser.error("--file needs a learning agent (--mc or --ql)")

training = args.train > 0
viewing = args.view
num_episodes = args.train

# Learned tables only make sense for the bins and action repeat they were
# trained with, so both are in the save file name.
SAVES_DIR = Path(__file__).parent / "saves"
num_bins = 0  # bins per continuous variable; 0 = raw observations
action_repeat = 4  # env steps per chosen action
# Part of a training run over which epsilon decays to its minimum.
EPSILON_DECAY_FRACTION = 0.7

if args.mc:
	num_bins = 10
	agent = MonteCarloEpsilonAgent(
		4,
		epsilon=0.01,
		discount=0.99,
		alpha=0.01,
		save_file=args.file or SAVES_DIR / f"monte_carlo_{num_bins}bins.json",
	)
elif args.ql:
	num_bins = 6
	action_repeat = 3
	agent = QLearningAgent(
		4,
		# Explore fully at first, then decay to 1% (see EPSILON_DECAY_FRACTION).
		epsilon=1.0,
		epsilon_min=0.01,
		discount=0.99,
		alpha=0.1,
		save_file=args.file
		or SAVES_DIR / f"q_learning_{num_bins}bins_repeat{action_repeat}.json",
	)
else:
	agent = LunarLanderV3_ManualAgent()
print(f"Using {type(agent).__name__}")


def make_env(render_mode):
	env = gym.make("LunarLander-v3", render_mode=render_mode)
	if action_repeat > 1:
		env = ActionRepeat(env, action_repeat)
	if num_bins > 0:
		# The learning agents need discrete states; ManualAgent needs the raw values.
		env = DiscretizeLander(env, num_bins=num_bins)
	return env


def quit_requested():
	# Keep any open plot window responsive (moving, resizing, zooming) while
	# the viewing loop runs. flush_events handles its GUI events without
	# redrawing or stealing focus, unlike plt.pause.
	if plt.get_fignums():
		plt.gcf().canvas.flush_events()

	# Quit when the window's close button (X) or the X key is pressed.
	for event in pygame.event.get():
		if event.type == pygame.QUIT or (
			event.type == pygame.KEYDOWN and event.key == pygame.K_x
		):
			return True
	return False


def run_episode(env, agent, check_quit=False, learn=False):
	"""Play one episode. Returns the (state, action, reward) history and the
	total reward, or None if the window was closed during the episode.
	With learn=True, a Q-learning agent learns after every step."""
	episode = []
	total_reward = 0.0
	observation, _ = env.reset()

	while True:
		if check_quit and quit_requested():
			return None

		# Store old observation and get action.
		old_observation = observation
		action = agent.get_action(observation)
		observation, reward, terminated, truncated, _ = env.step(action)

		# Keep track of episode and total reward.
		episode.append((old_observation, action, float(reward)))
		total_reward += float(reward)

		if learn and isinstance(agent, QLearningAgent):
			agent.learn(old_observation, action, float(reward), observation, terminated)

		if terminated or truncated:
			return episode, total_reward


# Training: run episodes without rendering, learning during or after each one.
if training:
	env = make_env(render_mode=None)
	env.reset()
	episode_total_rewards = []

	# Decay epsilon from its current value (1.0, or what a loaded file ended
	# with) to epsilon_min over the first 70% of this run, then keep it there.
	if isinstance(agent, TabularEpsilonAgent):
		agent.decay_epsilon_over(int(EPSILON_DECAY_FRACTION * num_episodes))

	for i in range(num_episodes):
		episode, total_reward = run_episode(env, agent, learn=True)
		if isinstance(agent, MonteCarloEpsilonAgent):
			agent.learn(episode)
		episode_total_rewards.append(total_reward)

		progress = f"Episode {i + 1}/{num_episodes}  reward {total_reward:7.1f}"
		if isinstance(agent, TabularEpsilonAgent):
			progress += f"  epsilon {agent.epsilon:.3f}"
			agent.end_episode()
		print(progress)

	env.close()

	if isinstance(agent, TabularEpsilonAgent):
		agent.save()
		print(f"Saved {len(agent.qa_table)} states to {agent.save_file}")

	plt.plot(range(num_episodes), episode_total_rewards)
	plt.xlabel("Episode")
	plt.ylabel("Total reward")
	# When viewing, open the plot without blocking so the viewer runs alongside it.
	plt.show(block=not viewing)
	if viewing:
		plt.pause(0.1)  # let the plot window draw once before viewing starts

# Viewing: loop the current policy in a window until it is closed.
if viewing:
	# Show the learned policy itself, without random exploration.
	if isinstance(agent, TabularEpsilonAgent):
		agent.epsilon = 0.0

	env = make_env(render_mode="human")
	env.reset()
	while run_episode(env, agent, check_quit=True) is not None:
		pass
	env.close()
