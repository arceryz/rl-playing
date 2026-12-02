import heapq
import itertools
from collections import defaultdict
from enum import IntEnum


class K(IntEnum):
	LOC = 0  # room the agent is in
	KEY_AB = 1  # where key AB is: a room name, or HELD
	KEY_BC = 2
	DOOR_AB_OPEN = 3  # True / False
	DOOR_BC_OPEN = 4


HELD = "held"
UNKNOWN = "unknown"  # belief value: the agent does not know this slot's value

State = tuple


def make_state(**values) -> State:
	s = [None] * len(K)
	for name, v in values.items():
		s[K[name]] = v
	return tuple(s)


def state_str(s: State) -> str:
	return ", ".join(f"{k.name}={s[k]}" for k in K)


def print_plan(start: State, goal: dict, plan: list[Action] | None):
	"""
	Print the start, the goal and every step of the plan with its resulting state.
	"""
	print(f"start: {state_str(start)}")
	print(f"goal:  { {k.name: v for k, v in goal.items()} }")
	if plan is None:
		print("no plan found")
		return

	s = start
	for i, a in enumerate(plan, 1):
		s = a.apply(s)
		print(f"  {i}. {a.name:<24}: {state_str(s)}")
	print(f"total cost: {sum(a.cost for a in plan)}")


class Action:
	"""
	A generic GOAP action: applicable when every precondition holds in the
	state; applying it overwrites the slots listed in its effects.
	"""

	def __init__(
		self, name: str, preconditions: dict, effects: dict, cost: float = 1.0
	):
		self.name = name
		self.cost = cost
		self.pre = tuple(preconditions.items())
		self.eff = tuple(effects.items())

	def applicable(self, s: State) -> bool:
		# A precondition value can be a frozenset, meaning "any of these values",
		# like HashSet.Contains in C#. Otherwise the slot must be equal.
		return all(
			s[k] in v if isinstance(v, frozenset) else s[k] == v for k, v in self.pre
		)

	def apply(self, s: State) -> State:
		new = list(s)
		for k, v in self.eff:
			new[k] = v
		return tuple(new)

	def __repr__(self):
		return self.name


class EscapeWorld:
	def __init__(self):
		self.rooms = []
		self.adjacencies = defaultdict(dict)
		# Doors, keyed by the unordered room pair. A frozenset is an immutable
		# (hence hashable) set, so frozenset((a, b)) == frozenset((b, a)) and
		# both directions find the same door. Value: (door symbol, key symbol).
		self.doors: dict[frozenset, tuple[K, K]] = {}
		self.keys: list[K] = []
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

	def add_room(self, name):
		self.rooms.append(name)

	def set_adjacent(self, a, b, cost=1):
		self.adjacencies[a][b] = cost
		self.adjacencies[b][a] = cost

	def add_door(self, a, b, door: K, key: K):
		"""
		Put a locked door between adjacent rooms a and b. The state slot
		`door` says whether it is open; it is unlocked with key `key`.
		"""
		self.doors[frozenset((a, b))] = (door, key)

	def add_key(self, key: K):
		"""
		Register a key that can be picked up. Where it lies is part of the
		state (state[key] == room name), not of the world.
		"""
		self.keys.append(key)

	def make_actions(self) -> list[Action]:
		"""
		Build the grounded action list from the current world layout and
		store it in self.actions. Call again after changing the world.
		"""
		actions = []

		for a, neighbours in self.adjacencies.items():
			for b, cost in neighbours.items():
				# Add move action between these adjacent objects.
				# If there is a door between them, require unlocking before moving.
				pre = {K.LOC: a}
				door = self.doors.get(frozenset((a, b)))
				if door is not None:
					door_sym, key_sym = door

					# Add condition that door must be unlocked.
					# Represented as a flag in the world state.
					# Optimistic: walk through when open OR believed open (unknown).
					pre[door_sym] = frozenset({True, UNKNOWN})
					actions.append(
						Action(
							f"unlock({door_sym.name})",
							{K.LOC: a, key_sym: HELD, door_sym: False},
							{door_sym: True},
						)
					)
				actions.append(Action(f"move({a},{b})", pre, {K.LOC: b}, cost))

		# A key can be picked up in whichever room it currently lies.
		for key in self.keys:
			for room in self.rooms:
				actions.append(
					Action(
						f"take({key.name})",
						{K.LOC: room, key: room},
						{key: HELD},
					)
				)

		self.actions = actions
		return actions


class Houdini:
	def __init__(self, world: EscapeWorld, state: State):
		self.world = world
		self.state = state  # the agent's BELIEF, which is what it plans on

	def run(self, goal: dict) -> bool:
		"""
		Plan on the belief, execute in the world, and replan when an action
		fails. A failure updates the belief with what was observed.
		"""
		while True:
			plan = self.make_plan(goal)
			if plan is None:
				print("no plan found")
				return False
			if not plan:  # empty plan: the goal already holds
				return True

			print_plan(self.state, goal, plan)
			for a in plan:
				ok, observed = self.world.execute(a)

				# Overwrite the believed slots with the observed true values.
				new = list(self.state)
				for k, v in observed.items():
					new[k] = v
				self.state = tuple(new)

				if ok:
					print(f"  executed {a.name}")
				else:  # If failure, we replan.
					seen = {k.name: v for k, v in observed.items()}
					print(f"  FAILED {a.name}, observed {seen}, replanning\n")
					break

	def make_plan(self, goal: dict) -> list[Action] | None:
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
		start = self.state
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
