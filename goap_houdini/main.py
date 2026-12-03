# An example that explores GOAP for escaping from a room in
# a simple ASCII text format. The only thing that matters is
# the choice made by the agent.

from world import *


# The world state is represented by `K`.
class K(IntEnum):
	LOC = 0
	KEY1 = 1
	KEY2 = 2
	DOOR1 = 3
	TUNNEL1 = 4
	BOX1 = 5


world = World(K)


# Unlock door and open.
world.add_action(
	Action(
		"open(door1)",
		{K.LOC: anyof("room-A", "room-B"), K.DOOR1: "closed"},
		{K.DOOR1: "open"},
		1,
	)
)
world.add_action(
	Action(
		"close(door1)",
		{K.LOC: anyof("room-A", "room-B"), K.DOOR1: "open"},
		{K.DOOR1: "closed"},
		1,
	)
)
world.add_action(
	Action(
		"unlock(door1)",
		{K.LOC: anyof("room-A", "room-B"), K.DOOR1: "locked", K.KEY1: "held"},
		{K.DOOR1: "closed"},
		1,
	)
)
world.add_action(
	Action(
		"lock(door1)",
		{K.LOC: anyof("room-A", "room-B"), K.DOOR1: "unlocked", K.KEY1: "held"},
		{K.DOOR1: "locked"},
		1,
	)
)

# Moving between the two rooms and escaping.
world.add_action(
	Action(
		"move(room-A, room-B)",
		{K.LOC: "room-A", K.DOOR1: "open"},
		{K.LOC: "room-B"},
		1.0,
	)
)
world.add_action(
	Action(
		"move(room-B, room-A)",
		{K.LOC: "room-B", K.DOOR1: "open"},
		{K.LOC: "room-A"},
		1.0,
	)
)
world.add_action(
	Action(
		"crawl_through(tunnel1)",
		{K.LOC: "room-B", K.TUNNEL1: "unlocked"},
		{K.LOC: "outside", K.TUNNEL1: "collapsed"},
		1.0,
	)
)

# Opening tunnel.
world.add_action(
	Action(
		"unlock(tunnel1)",
		{K.LOC: "room-B", K.TUNNEL1: "locked", K.KEY2: "held"},
		{K.TUNNEL1: "unlocked"},
		1.0,
	)
)

# Opening box and getting key1.
world.add_action(
	Action("open(box1)", {K.LOC: "room-A", K.BOX1: "closed"}, {K.BOX1: "open"}, 1.0)
)
world.add_action(
	Action("close(box1)", {K.LOC: "room-A", K.BOX1: "open"}, {K.BOX1: "closed"}, 1.0)
)
world.add_action(
	Action(
		"take(key1, box1)",
		{K.LOC: "room-A", K.KEY1: "box1", K.BOX1: "open"},
		{K.KEY1: "held"},
		1.0,
	)
)
world.add_action(
	Action(
		"put(key1, box1)",
		{K.LOC: "room-A", K.KEY1: "held", K.BOX1: "open"},
		{K.KEY1: "box1"},
		1.0,
	)
)

# Getting key2.
world.add_action(
	Action(
		"take(key2, room-B)", {K.LOC: "room-B", K.KEY2: "room-B"}, {K.KEY2: "held"}, 1
	)
)
world.add_action(
	Action(
		"put(key2, room-B)", {K.LOC: "room-B", K.KEY2: "held"}, {K.KEY2: "room-B"}, 1
	)
)

belief = make_state(
	K,
	{
		K.LOC: "room-A",
		K.KEY1: "box1",
		K.KEY2: "room-B",
		K.DOOR1: "locked",
		K.TUNNEL1: "locked",
		K.BOX1: "closed",
	},
)

world.state = make_state(
	K,
	{
		K.LOC: "room-A",
		K.KEY1: "box1",
		K.KEY2: "room-B",
		K.DOOR1: "locked",
		K.TUNNEL1: "locked",
		K.BOX1: "closed",
	},
)

goal = {
	K.KEY1: "box1",
	K.BOX1: "closed",
	K.DOOR1: "closed",
	K.KEY2: "room-B",
	K.LOC: "outside",
}

agent = Houdini(world, belief)
agent.achieve(goal)
