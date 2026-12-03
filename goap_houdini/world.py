import heapq
import itertools
from enum import IntEnum
from typing import Any

State = tuple
Substate = dict[int, Any]

UNKNOWN = "unknown"


def make_state(K: type[IntEnum], values: Substate) -> State:
	s = [UNKNOWN] * len(K)
	for index, val in values.items():
		s[index] = val
	return tuple(s)


def state_str(K: type[IntEnum], s: State) -> str:
	return ", ".join(f"{k.name}={s[k]}" for k in K)


def anyof(*values):
	return frozenset(values)


def print_plan(K: type[IntEnum], start: State, goal: dict, plan: list[Action] | None):
	"""
	Print the start, the goal and every step of the plan with its resulting state.
	"""
	print(f"start: {state_str(K, start)}")
	print(f"goal:  { {k.name: v for k, v in goal.items()} }")
	if plan is None:
		print("no plan found")
		return

	s = start
	for i, a in enumerate(plan, 1):
		s = a.apply(s)
		print(f"  {i}. {a.name:<24}: {state_str(K, s)}")
	print(f"total cost: {sum(a.cost for a in plan)}")


class Action:
	"""
	A generic GOAP action: applicable when every precondition holds in the
	state; applying it overwrites the slots listed in its effects.
	"""

	def __init__(
		self, name: str, preconditions: Substate, effects: Substate, cost: float = 1.0
	):
		self.name = name
		self.cost = cost
		self.pre = tuple(preconditions.items())
		self.eff = tuple(effects.items())

	def applicable(self, s: State) -> bool:
		# We mark an action as applicable if all of its preconditions are satisfied.
		# If a condition is a set, then any condition is good.
		# Else, an equal match is needed.
		# If UNKNOWN, assume possible.
		return all(
			s[k] == UNKNOWN or (s[k] in v if isinstance(v, frozenset) else s[k] == v)
			for k, v in self.pre
		)

	def apply(self, s: State) -> State:
		new = list(s)
		for k, v in self.eff:
			new[k] = v
		return tuple(new)

	def __repr__(self):
		return self.name


class World:
	def __init__(self, K: type[IntEnum]):
		self.K = K
		self.actions: list[Action] = []
		self.state: State = ()  # the true state, hidden from the agent

	def execute(self, a: Action) -> tuple[bool, dict]:
		"""
		Try action `a` against the true state. Returns whether it succeeded
		and an observation: the true values (after acting) of every slot `a`
		depends on, or changes, so the agent can copy them into its belief.
		"""
		ok = a.applicable(self.state)
		if ok:  # If OK we apply it to the world.
			self.state = a.apply(self.state)
		# a.pre + a.eff concatenates the two tuples of (key, value) pairs.
		return ok, {k: self.state[k] for k, _ in a.pre + a.eff}

	def add_action(self, action: Action):
		self.actions.append(action)


class Houdini:
	def __init__(self, world: World, beliefs: State):
		self.world = world
		self.beliefs = beliefs

	def achieve(self, goal: dict) -> bool:
		"""
		Plan on the belief, execute in the world, and replan when an action
		fails. A failure updates the belief with what was observed.
		"""
		while True:
			plan = self._plan(goal)
			if plan is None:
				print("no plan found")
				return False
			if not plan:  # empty plan: the goal already holds
				return True

			print_plan(self.world.K, self.beliefs, goal, plan)
			for a in plan:
				ok, observed = self.world.execute(a)

				# Overwrite the believed slots with the observed true values.
				new = list(self.beliefs)
				for k, v in observed.items():
					new[k] = v
				self.beliefs = tuple(new)

				if ok:
					print(f"  executed {a.name}")
				else:  # If failure, we replan.
					seen = {k.name: v for k, v in observed.items()}
					print(f"  FAILED {a.name}, observed {seen}, replanning\n")
					break

	def _plan(self, goal: dict) -> list[Action] | None:
		"""
		Forward A* from self.state to any state satisfying `goal`.
		`goal` is a sparse condition {K.X: value}. Keys that are absent are
		"don't care". Returns the list of actions, or None if unreachable.
		"""
		goal_items = tuple(goal.items())

		def satisfied(s: State) -> bool:
			return all(s[k] == v for k, v in goal_items)

		def h(s: State) -> float:
			return sum(s[k] != v for k, v in goal_items)

		tie = itertools.count()  # infinite counter: next(tie) -> 0, 1, 2, ...
		start = self.beliefs
		frontier = [(h(start), next(tie), 0.0, start, [])]
		best_g = {start: 0.0}  # cheapest known cost to reach each state

		while frontier:
			# Get most promising next frontier state for expansion.
			_, _, g, s, plan = heapq.heappop(frontier)

			if g > best_g[s]:
				continue
			if satisfied(s):
				return plan

			for a in self.world.actions:
				if not a.applicable(s):
					continue

				# Compute resulting next state and push it when it is an improvement.
				ns = a.apply(s)
				ng = g + a.cost
				if ng < best_g.get(ns, float("inf")):
					best_g[ns] = ng
					heapq.heappush(
						frontier, (ng + h(ns), next(tie), ng, ns, plan + [a])
					)

		return None
