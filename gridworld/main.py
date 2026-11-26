from gridworld_env import *
from enum import Enum

a_cell = Pos(1, 0)
a2_cell = Pos(1, 4)

b_cell = Pos(3, 0)
b2_cell = Pos(3, 2)

world_cells = []
for x in range(5):
    for y in range(5):
        world_cells.append(Pos(x, y))

class Actions(Enum):
    Left = Pos(-1, 0)
    Right = Pos(1, 0)
    Up = Pos(0, -1)
    Down = Pos(0, 1)

rewards = [
    -1,
    5,
    10,
]

def dynamics_fn(s: Pos, a: Actions, s2: Pos, r: float):
    # Teleporting from A to A'
    if s == a_cell:
        if s2 == a2_cell and r == 10:
            return 1
        else:
            return 0

    # Teleporting from B to B'
    if s == b_cell:
        if s2 == b2_cell and r == 5:
            return 1
        else:
            return 0

    # If this state+action stays within the world, then
    # assign probability to s2 being that position.
    # Else we assign a probability of 1 to not moving.
    # This is the same as bumping into a wall.
    if s + a.value in world_cells:
        if s + a.value == s2 and r == -1:
            return 1
    else:
        if s == s2 and r == -1:
            return 1    
    
    # Anything else.
    return 0

env = GridWorld(world_cells, Actions, rewards, dynamics_fn, render_mode="human")
clock = pygame.time.Clock()

running = True
while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        env.handle_event(event)

    env.render()
    clock.tick(30)  # limit to 30 frames per second

env.close()
