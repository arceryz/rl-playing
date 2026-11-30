"""
## Action Space
There are four discrete actions available:
    - 0: do nothing
- 1: fire left orientation engine
- 2: fire main engine
- 3: fire right orientation engine

## Observation Space
The state is an 8-dimensional vector: the coordinates of the lander in `x` & `y`, its linear
velocities in `x` & `y`, its angle, its angular velocity, and two booleans
that represent whether each leg is in contact with the ground or not.
"""


class ManualAgent:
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
