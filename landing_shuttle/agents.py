import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np


class LunarLanderV3_ManualAgent:
	def __init__(self):
		pass

	def get_action(self, obs):
		x, y, vx, vy, ang, angvel, lc, rc = obs

		# Lean towards the pad (x = 0), but never more than 0.4 rad (~22 degrees).
		angle_targ = x * 0.5 + vx * 1.0
		angle_targ = max(-0.4, min(angle_targ, 0.4))
		# Hover higher the further we are from the pad sideways.
		hover_targ = 0.55 * abs(x)

		# PD control: error to target, damped by the current rate of change.
		angle_todo = (angle_targ - ang) * 0.5 - angvel * 1.0
		hover_todo = (hover_targ - y) * 0.5 - vy * 0.5

		if lc or rc:  # touching down: stop rotating, only soften the fall
			angle_todo = 0
			hover_todo = -vy * 0.5

		if hover_todo > abs(angle_todo) and hover_todo > 0.05:
			return 2  # main engine
		if angle_todo < -0.05:
			return 3  # right engine (rotates clockwise)
		if angle_todo > 0.05:
			return 1  # left engine (rotates counter-clockwise)
		return 0  # do nothing


class TabularEpsilonAgent:
	"""Shared base for the tabular agents: a Q-table, epsilon-greedy actions
	with a decaying epsilon, and saving/loading.

	Works with any env whose observations are hashable discrete states
	(ints or tuples) and whose actions are 0 .. n_actions - 1."""

	def __init__(
		self,
		n_actions,
		epsilon=0.1,
		epsilon_min=None,
		epsilon_decay=1.0,
		discount=0.99,
		alpha=0.1,
		save_file=None,
	):
		self.n_actions = n_actions
		self.rng = np.random.default_rng()
		self.discount = discount
		self.alpha = alpha

		# Exploration: epsilon is multiplied by epsilon_decay after every episode
		# (see end_episode) until it reaches epsilon_min. The defaults keep it fixed.
		self.epsilon = epsilon
		self.epsilon_min = epsilon if epsilon_min is None else epsilon_min
		self.epsilon_decay = epsilon_decay

		# Maps state -> array of action values. Unseen states count as all zeros.
		self.qa_table = defaultdict(lambda: np.zeros(n_actions))

		# File used by save() and load(). If it already exists, continue from it.
		self.save_file = Path(save_file) if save_file is not None else None
		if self.save_file is not None and self.save_file.exists():
			self.load()
			print(f"Loaded {len(self.qa_table)} states from {self.save_file}")

	def tables(self):
		"""Per-state tables to save, by name. Subclasses can add their own."""
		return {"q": self.qa_table}

	def get_action(self, state):
		# Greedy action with probability 1-e, otherwise random.
		if self.rng.random() < self.epsilon:
			return int(self.rng.integers(self.n_actions))

		# .get instead of [] so looking up an unseen state does not add it to
		# the table. An unseen state has all actions tied at zero.
		q = self.qa_table.get(state)
		if q is None:
			return int(self.rng.integers(self.n_actions))
		# Break ties between equally good actions randomly.
		return int(self.rng.choice(np.flatnonzero(q == q.max())))

	def end_episode(self):
		"""Call after every training episode to decay epsilon."""
		self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

	def decay_epsilon_over(self, episodes):
		"""Set epsilon_decay so that epsilon goes from its current value to
		epsilon_min in `episodes` calls to end_episode(), then stays there."""
		if episodes <= 0 or self.epsilon <= self.epsilon_min:
			self.epsilon_decay = 1.0
		elif self.epsilon_min <= 0:
			raise ValueError("Exponential decay needs epsilon_min > 0")
		else:
			self.epsilon_decay = (self.epsilon_min / self.epsilon) ** (1 / episodes)

	def save(self, path=None):
		"""Write epsilon and the learned tables to a JSON file, one state per
		line: {"state": [...], "q": [...], ...}"""
		path = Path(path) if path is not None else self.save_file
		if path is None:
			raise ValueError("No file given to save to")
		path.parent.mkdir(parents=True, exist_ok=True)

		lines = []
		for state in sorted(self.qa_table):
			entry = {"state": list(state) if isinstance(state, tuple) else state}
			for name, table in self.tables().items():
				entry[name] = table[state].tolist()
			lines.append("    " + json.dumps(entry))

		text = (
			"{\n"
			f'  "n_actions": {self.n_actions},\n'
			f'  "epsilon": {self.epsilon},\n'
			'  "states": [\n' + ",\n".join(lines) + "\n  ]\n"
			"}\n"
		)

		# Write to a temporary file first, so an interrupted save (e.g. Ctrl+C)
		# never leaves a half-written file behind.
		tmp = path.with_suffix(path.suffix + ".tmp")
		tmp.write_text(text, encoding="utf-8")
		os.replace(tmp, path)

	def load(self, path=None):
		"""Replace epsilon and the learned tables with the contents of a file
		from save(), so training continues where it stopped."""
		path = Path(path) if path is not None else self.save_file
		if path is None:
			raise ValueError("No file given to load from")
		data = json.loads(path.read_text(encoding="utf-8"))

		if data["n_actions"] != self.n_actions:
			raise ValueError(
				f"{path} has {data['n_actions']} actions, agent has {self.n_actions}"
			)
		self.epsilon = data.get("epsilon", self.epsilon)

		for name, table in self.tables().items():
			dtype = table.default_factory().dtype
			table.clear()
			for entry in data["states"]:
				# JSON has no tuples: turn lists back into tuples so they are hashable.
				state = entry["state"]
				state = tuple(state) if isinstance(state, list) else state
				table[state] = np.array(entry[name], dtype=dtype)


class MonteCarloEpsilonAgent(TabularEpsilonAgent):
	"""Every-visit Monte Carlo control: learns from complete episodes."""

	def __init__(self, n_actions, **kwargs):
		# How often each (s,a) pair was updated; used when alpha <= 0 to take
		# the exact mean of all returns. Created before super().__init__ so a
		# save file can be loaded into it.
		self.qa_count = defaultdict(lambda: np.zeros(n_actions, dtype=int))
		super().__init__(n_actions, **kwargs)

	def tables(self):
		return {"q": self.qa_table, "count": self.qa_count}

	def learn(self, episode):
		g = 0

		# Update expected returns and mean counts for all seen (s,a) pairs.
		for i in range(len(episode) - 1, -1, -1):
			o, a, r = episode[i]

			# Update return by formula Gt = Rt + yGt+1
			# We iterate backwards.
			g = r + self.discount * g
			qa = self.qa_table[o][a]
			n = self.qa_count[o][a] + 1

			# Every Visit: Every time we encounter (q,a) we update the expected return.
			alpha = self.alpha if self.alpha > 0 else 1.0 / n
			self.qa_table[o][a] = qa + alpha * (g - qa)
			self.qa_count[o][a] = n


class QLearningAgent(TabularEpsilonAgent):
	"""Tabular Q-learning: learns after every step, towards the reward plus the
	discounted value of the best action in the next state."""

	def learn(self, state, action, reward, next_state, terminated):
		# At a true end of the episode (landed or crashed) there is no future
		# value. A time-limit truncation is not a real end, so it still bootstraps.
		if terminated:
			target = reward
		else:
			next_q = self.qa_table.get(next_state)
			target = reward + self.discount * (
				next_q.max() if next_q is not None else 0.0
			)

		q = self.qa_table[state]
		q[action] += self.alpha * (target - q[action])
