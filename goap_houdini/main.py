# An example that explores GOAP for escaping from a room in
# a simple ASCII text format. The only thing that matters is
# the choice made by the agent.

from world import *

env = EscapeWorld()

env.add_room("room-A")
env.add_room("room-B")
env.add_room("room-C")

env.set_adjacent("room-A", "room-B")
env.set_adjacent("room-B", "room-C")

env.add_door("room-A", "room-B", door=K.DOOR_AB_OPEN, key=K.KEY_AB)
env.add_door("room-B", "room-C", door=K.DOOR_BC_OPEN, key=K.KEY_BC)
env.add_key(K.KEY_AB)
env.add_key(K.KEY_BC)

env.make_actions()

# The truth: both doors are locked.
env.state = make_state(
	LOC="room-A",
	KEY_AB="room-A",
	KEY_BC="room-A",
	DOOR_AB_OPEN=False,
	DOOR_BC_OPEN=False,
)
# The agent's belief: same, except it does not know the doors' state.
belief = make_state(
	LOC="room-A",
	KEY_AB="room-A",
	KEY_BC="room-A",
	DOOR_AB_OPEN=UNKNOWN,
	DOOR_BC_OPEN=UNKNOWN,
)
goal = {K.LOC: "room-C"}

agent = Houdini(env, belief)
agent.run(goal)
