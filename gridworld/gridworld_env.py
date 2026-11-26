from typing import NamedTuple
from enum import Enum
from pprint import pprint

import gymnasium as gym
import numpy as np
import pygame
import math

class Pos(NamedTuple):
    x: int  # column, grows to the right
    y: int  # row, grows downward (same as the screen)

    def __add__(self, other):
        return Pos(self.x + other.x, self.y + other.y)
    
    def __repr__(self):
        return f"({self.x},{self.y})"

# Shown in the help panel (H). Keep in sync with handle_event.
HELP_LINES = [
    ("H", "Toggle this help"),
    ("O", "Optimal value and policy"),
    ("P", "Toggle policy arrows"),
    ("V", "Toggle value numbers"),
    ("R", "Reset policy to equiprobable random"),
    ("0", "Reset all values to 0"),
    ("I", "Value iteration: one sweep"),
    ("E", "Policy evaluation until convergence"),
    ("K", "Policy evaluation: one sweep (two-array)"),
    ("G", "Policy improvement (greedy)"),
    ("Scroll", "Zoom"),
    ("Right drag", "Pan"),
]


class GridWorld(gym.Env):
    metadata = {"render_modes": ["human"]}  # tells Gymnasium which modes this env supports

    def __init__(self, 
                 world_cells: list[Pos], 
                 actions: type[Enum],  # the Enum class itself; iterating it gives its members
                 rewards: list[float],
                 dynamics_fn,
                 discount=1.0,
                 cell_colors: dict[Pos, str] | None = None,  # background color per state, for debugging
                 render_mode="human",
                 window_size=800):

        self.cell_colors = cell_colors or {}
        self.render_mode = render_mode
        self.world_cells = world_cells
        self.actions = actions
        self.rewards = rewards
        self.dynamics_fn = dynamics_fn
        self.discount = discount
        self.policy = self._get_equiprobable_policy()
        self.values = {pos: 0.0 for pos in world_cells}  # the number shown in each cell

        # This will build the dynamics table.
        self._generate_dynamics_map()

        # Rendering stuff:
        # Fit the bounding box of all cells into the window.
        self.window_size = window_size
        self.min_x = min(p.x for p in world_cells)
        self.min_y = min(p.y for p in world_cells)
        width = max(p.x for p in world_cells) - self.min_x + 1
        height = max(p.y for p in world_cells) - self.min_y + 1
        self.cell_size = self.window_size / max(width, height)
        self.zoom = 1.0
        self.show_policy = True  # toggled with the P key
        self.show_values = True  # toggled with the V key
        self.show_help = True  # toggled with the H key
        self.dynamics_map: dict[dict[dict[dict[float]]]]
        self.offset = pygame.Vector2(0, 0)

        self.screen = None  # the window is created on the first render() call
        if self.render_mode == "human":
            self._open_window()

    def step(self, action):
        return super().step(action)

    def reset(self, *, seed=None, options=None):
        return super().reset(seed=seed, options=options)

    def _generate_dynamics_map(self):
        """
        Generate a dynamics table that maps every tuple (s,a,s',r) to a probability.
        Entries with zero probability are excluded.
        This is a nested dictionary.
        """
        dyn = {}
        for s in self.world_cells:
            for a in self.actions:
                total_prob = 0

                # Determine the PDF for each (s',r) given (s,a).
                for s2 in self.world_cells:
                    for r in self.rewards:
                        # Sample the dynamics function.
                        # If it is greater than 0, we insert it into the table.
                        p = self.dynamics_fn(s,a,s2,r)
                        if p > 0:
                            total_prob += p
                            dyn.setdefault(s, {}).setdefault(a, {}).setdefault(s2, {})[r] = p

                # Total probability does not sum to 1. Problem.
                if not math.isclose(total_prob, 1):
                    print(f"Warning: ({s},{a}) PDF sums to {total_prob} != 1")
        #pprint(dyn, width=60, sort_dicts=False)
        self.dynamics_map = dyn

        # Terminal states: every action stays in s with reward 0, with certainty.
        self.terminal_states = {
            s for s in self.world_cells
            if all(dyn.get(s, {}).get(a) == {s: {0: 1}} for a in self.actions)
        }

    def _value_iteration_step(self, values):
        """
        Performs one step of value iteration on the value map.
        """
        for s in self.world_cells:
            maxval = -math.inf  # any real action value beats this, even negative ones
            for a in self.actions:
                exp = 0.0
                pdf: dict[Pos, dict[float, float]] = self.dynamics_map[s][a]
                for (s2, s2map) in pdf.items():
                    for (reward, prob) in s2map.items():
                        exp += prob * (reward + self.discount * values[s2])
                maxval = max(exp, maxval)
            values[s] = maxval
        pass

    def _policy_evaluation_2arr_step(self, values, policy):
        """
        Performs one step of policy evaluation (prediction of value function).
        Given the currently set policy.
        """
        new_values = values.copy()
        for s in self.world_cells:
            v = values[s]
            state_actions = policy[s]

            # Compute new expected return for this state.
            exp_return = 0
            for a in state_actions:
                pdf = self.dynamics_map[s][a]
                for (s2, s2map) in pdf.items():
                    for (reward, prob) in s2map.items():
                        exp_return += prob * (reward + self.discount * values[s2])
            exp_return /= len(state_actions)
            new_values[s] = exp_return
        return new_values
    
    def _policy_evaluation(self, policy):
        """
        Performs one step of policy evaluation (prediction of value function).
        Given the currently set policy.
        """
        values = {}
        for s in self.world_cells:
            values[s] = 0
        delta = 0
        for i in range(1000):
            delta = 0
            for s in self.world_cells:
                v = values[s]
                state_actions = policy[s]

                # Compute new expected return for this state.
                exp_return = 0
                for a in state_actions:
                    pdf = self.dynamics_map[s][a]
                    for (s2, s2map) in pdf.items():
                        for (reward, prob) in s2map.items():
                            exp_return += prob * (reward + self.discount * values[s2])
                exp_return /= len(state_actions)
                values[s] = exp_return
                delta = max(delta, math.fabs(v - exp_return))
            if delta < 1e-6:
                break
        print(f"Policy Evaluation delta={delta}")
        return values

    def _get_equiprobable_policy(self):
        """
        Returns equiprobable random policy.
        """
        policy = {}
        for s in self.world_cells:
            policy[s] = list(self.actions)
        return policy

    def _get_zero_values(self):
        values = {}
        for s in self.world_cells:
            values[s] = 0
        return values

    def _get_greedy_value_policy(self, value_map: dict[Pos, float]):
        """
        Compute the greedy policy with respect to the current value function.
        """
        policy = {}
        for s in self.world_cells:
            max_actions: list[Enum] = []
            max_return = -9999999
            for a in self.actions:
                pdf = self.dynamics_map[s][a]

                # Compute expected return for this (s,a) pair.
                exp_return = 0
                for (s2, s2map) in pdf.items():
                    for (reward, prob) in s2map.items():
                        exp_return += prob * (reward + self.discount * self.values[s2])

                if math.fabs(max_return - exp_return) < 1e-3:
                    max_actions.append(a)
                elif exp_return > max_return:
                    max_actions = [ a ]
                    max_return = exp_return
                
            policy[s] = max_actions
        return policy

    def _open_window(self):
        pygame.init()
        self.screen = pygame.display.set_mode((self.window_size, self.window_size))
        pygame.display.set_caption("GridWorld")
        self._update_font()
        self.help_font = pygame.font.Font(None, 24)  # fixed size: the help panel doesn't zoom

    def _update_font(self):
        # Text must be re-created at a new size whenever the zoom changes
        cell = self.cell_size * self.zoom
        # Big cells: text grows like sqrt(cell), so about 1/3 of the cell when zoomed in.
        # Small cells: capped at 1/2 of the cell, so the text fills more of it.
        size = min(cell * 0.6, 4 * cell ** 0.5)
        self.font = pygame.font.Font(None, max(1, int(size)))  # None = pygame's default font

    def handle_event(self, event):
        """Zoom with the scroll wheel, pan by dragging with the middle mouse button."""
        if event.type == pygame.MOUSEWHEEL:
            mouse = pygame.Vector2(pygame.mouse.get_pos())
            world = (mouse - self.offset) / self.zoom  # the grid point under the cursor

            self.zoom *= 1.1 ** event.y  # event.y is +1 (scroll up) or -1 (scroll down)
            self.zoom = max(0.2, min(self.zoom, 20))

            self.offset = mouse - world * self.zoom  # keep that point under the cursor
            self._update_font()

        elif event.type == pygame.MOUSEMOTION and event.buttons[2]:  # buttons = (left, middle, right)
            self.offset += event.rel  # rel = how far the mouse moved since the last event

        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_h:
                self.show_help = not self.show_help
            if event.key == pygame.K_p:
                self.show_policy = not self.show_policy
            if event.key == pygame.K_v:
                self.show_values = not self.show_values
            if event.key == pygame.K_r: 
                self.policy = self._get_equiprobable_policy()
            if event.key == pygame.K_0:
                self.values = self._get_zero_values()

            if event.key == pygame.K_o: # Optimal Policy
                for i in range(100):
                    self._value_iteration_step(self.values)
                self.policy = self._get_greedy_value_policy(self.values)
            if event.key == pygame.K_i: # Value Iteration
                self._value_iteration_step(self.values)
            if event.key == pygame.K_e: # Policy Evaluation
                self.values = self._policy_evaluation(self.policy)
            if event.key == pygame.K_k: # Policy Evaluation
                self.values = self._policy_evaluation_2arr_step(self.values, self.policy)
            if event.key == pygame.K_g: # Policy Improvement (Greedy Policy)
                self.policy = self._get_greedy_value_policy(self.values)
                

    def render(self):
        if self.render_mode != "human":
            return

        self.screen.fill("white")  # clear the previous frame
        size = self.cell_size * self.zoom  # cell size on screen
        screen_rect = self.screen.get_rect()

        # Debug colors as cell backgrounds. Drawn first, so arrows and text go on top.
        for s, color in self.cell_colors.items():
            pygame.draw.rect(self.screen, color, self._cell_rect(s))

        if self.show_policy:
            self._draw_policy(size)

        for pos in self.world_cells:
            rect = self._cell_rect(pos)
            if not screen_rect.colliderect(rect):
                continue  # off-screen: skip drawing it

            pygame.draw.rect(self.screen, "black", rect, width=1)  # 1px border

            if self.show_values and size >= 20:  # only draw numbers when shown and large enough to read
                # Text is rendered to its own surface, then copied (blitted) onto the screen
                text = self.font.render(f"{self.values[pos]:.2f}", True, "black")
                self.screen.blit(text, text.get_rect(center=rect.center))

        if self.show_help:
            self._draw_help()  # drawn last, so it sits on top of the grid

        pygame.display.flip()  # show everything drawn since the last flip

    def _draw_help(self):
        """Draw a panel listing the key bindings in the top-left corner."""
        pad = 10
        line_height = self.help_font.get_linesize()
        key_width = max(self.help_font.size(key)[0] for key, _ in HELP_LINES)  # size() = (width, height) of the text
        desc_width = max(self.help_font.size(desc)[0] for _, desc in HELP_LINES)

        # SRCALPHA gives the surface transparency, so the grid shows through faintly
        panel = pygame.Surface((key_width + desc_width + 3 * pad, len(HELP_LINES) * line_height + 2 * pad), pygame.SRCALPHA)
        panel.fill((255, 255, 255, 230))  # (r, g, b, alpha): almost opaque white
        pygame.draw.rect(panel, "black", panel.get_rect(), width=1)

        for i, (key, desc) in enumerate(HELP_LINES):
            y = pad + i * line_height
            panel.blit(self.help_font.render(key, True, "black"), (pad, y))
            panel.blit(self.help_font.render(desc, True, "gray30"), (2 * pad + key_width, y))

        self.screen.blit(panel, (10, 10))

    def _draw_policy(self, size):
        """
        Draw an arrow for every action the policy picks in each state:
        blue for a normal step, red for a jump to a state that is not a neighbour.
        """
        line_width = max(1, round(size / 40))
        for s, actions in self.policy.items():
            if s in self.terminal_states:
                continue  # nothing happens in a terminal state
            start = self._cell_center(s)
            for a in actions:
                # Where this action can actually lead, according to the dynamics
                jumps = [s2 for s2 in self.dynamics_map[s][a] if abs(s2.x - s.x) + abs(s2.y - s.y) > 1]

                if not jumps:
                    # Normal step (or bumping into an edge): short arrow in the action's direction
                    target = self._cell_center(s + a.value)
                    self._draw_arrow(start, start + (target - start) / 3, "blue", line_width, size)

                for s2 in jumps:
                    # Long jump: arrow to the destination, stopping short of its center
                    target = self._cell_center(s2)
                    end = target - (target - start).normalize() * size / 3
                    self._draw_arrow(start, end, "red", line_width, size)

    def _draw_arrow(self, start, end, color, line_width, size):
        if end == start:
            return  # no direction to draw
        pygame.draw.line(self.screen, color, start, end, line_width)

        # Arrowhead: two short lines from the tip, angled 30° away from the shaft
        back = (start - end).normalize() * size * 0.2
        pygame.draw.line(self.screen, color, end, end + back.rotate(30), line_width)
        pygame.draw.line(self.screen, color, end, end + back.rotate(-30), line_width)

    def _cell_rect(self, pos):
        """Screen rectangle of a grid cell."""
        size = self.cell_size * self.zoom
        left, top = self.offset
        # Round both edges (not the width) so neighbouring tiles line up without gaps.
        x0 = round(left + (pos.x - self.min_x) * size)
        y0 = round(top + (pos.y - self.min_y) * size)
        x1 = round(left + (pos.x - self.min_x + 1) * size)
        y1 = round(top + (pos.y - self.min_y + 1) * size)
        return pygame.Rect(x0, y0, x1 - x0, y1 - y0)

    def _cell_center(self, pos):
        """Screen position (in pixels) of the center of a grid cell."""
        size = self.cell_size * self.zoom
        return self.offset + pygame.Vector2(pos.x - self.min_x + 0.5, pos.y - self.min_y + 0.5) * size

    def close(self):
        if self.screen is not None:
            pygame.quit()
            self.screen = None