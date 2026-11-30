from enum import Enum

from gridworld_env import *


def example1():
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
        0,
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
            if s + a.value == s2 and r == 0:
                return 1
        else:
            if s == s2 and r == -1:
                return 1

        # Anything else.
        return 0

    return GridWorld(world_cells, Actions, rewards, dynamics_fn, 0.9)


def example2():
    terminal_cells = [Pos(0, 0), Pos(3, 3)]
    world_cells = []
    for x in range(4):
        for y in range(4):
            world_cells.append(Pos(x, y))

    class Actions(Enum):
        Left = Pos(-1, 0)
        Right = Pos(1, 0)
        Up = Pos(0, -1)
        Down = Pos(0, 1)

    rewards = [
        0,
        -1,
    ]

    def dynamics_fn(s: Pos, a: Actions, s2: Pos, r: float):
        # Terminal cells map to themselves, else to zero.
        if s in terminal_cells:
            if s == s2 and r == 0:
                return 1
            else:
                return 0

        # Steps inside and outside rewarded -1.
        if s + a.value in world_cells:
            if s + a.value == s2 and r == -1:
                return 1
        else:
            if s == s2 and r == -1:
                return 1

        # Anything else.
        return 0

    return GridWorld(world_cells, Actions, rewards, dynamics_fn, 1)


def example3():
    """
    Three islands. Every step costs -1, so the agent looks for the shortest route to T.
    Island 1 has teleporter A to cell a on island 2, island 2 has teleporter B to cell b
    on island 3, and island 3 holds the terminal cell T.
    Any action taken in a hazard X costs -10. On island 3 the short way to T crosses
    two hazards; the long way around the ring avoids them.
    """
    # '.' = water (not a state), '#' = land.
    # A, B = teleporters, a, b = where they land, T = terminal, X = hazard.
    MAP = """
.##.......................................
####A.......####X#####....................
###X#.......#a#...#####.........######....
.####.........##..#B###........##....##...
..###..........#..#............#..##..#...
.#####.........####.........b###..##..###.
.##..##...........#.........#.....#.....#.
.#....#.........####........##XXT########.
"""
    special = {}
    hazards = set()
    world_cells = []
    for y, row in enumerate(MAP.strip("\n").split("\n")):
        for x, ch in enumerate(row):
            if ch == ".":
                continue
            world_cells.append(Pos(x, y))
            if ch == "X":
                hazards.add(Pos(x, y))
            elif ch != "#":
                special[ch] = Pos(x, y)

    teleports = {special["A"]: special["a"], special["B"]: special["b"]}
    terminal = special["T"]
    cell_set = set(
        world_cells
    )  # fast "is this land?" checks; a list would be slow here

    # Debug colors (any pygame color name or (r, g, b) tuple)
    cell_colors = {s: "mediumpurple" for s in teleports}
    cell_colors[terminal] = "lightgreen"
    cell_colors.update({s: "lightcoral" for s in hazards})

    class Actions(Enum):
        Left = Pos(-1, 0)
        Right = Pos(1, 0)
        Up = Pos(0, -1)
        Down = Pos(0, 1)

    rewards = [
        0,
        -1,
        -10,
    ]

    def dynamics_fn(s: Pos, a: Actions, s2: Pos, r: float):
        # Terminal cell maps to itself with reward 0.
        if s == terminal:
            return 1 if s2 == s and r == 0 else 0

        # Teleporter: every action jumps to its destination.
        if s in teleports:
            return 1 if s2 == teleports[s] and r == -1 else 0

        # Normal step; stepping into water means staying in place.
        # Moving out of a hazard works the same, but costs -10.
        target = s + a.value
        if target not in cell_set:
            target = s
        step_reward = -10 if s in hazards else -1
        return 1 if s2 == target and r == step_reward else 0

    return GridWorld(
        world_cells, Actions, rewards, dynamics_fn, 1, cell_colors=cell_colors
    )


env = example3()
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
