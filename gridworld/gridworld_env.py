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

class GridWorld(gym.Env):
    metadata = {"render_modes": ["human"]}  # tells Gymnasium which modes this env supports

    def __init__(self, 
                 world_cells: list[Pos], 
                 actions: type[Enum],  # the Enum class itself; iterating it gives its members
                 rewards: list[float],
                 dynamics_fn,
                 render_mode=None,
                 window_size=800):
        
        self.render_mode = render_mode
        self.world_cells = world_cells
        self.actions = actions
        self.rewards = rewards
        self.dynamics_fn = dynamics_fn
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

    def _open_window(self):
        pygame.init()
        self.screen = pygame.display.set_mode((self.window_size, self.window_size))
        pygame.display.set_caption("GridWorld")
        self._update_font()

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

    def render(self):
        if self.render_mode != "human":
            return

        self.screen.fill("white")  # clear the previous frame
        size = self.cell_size * self.zoom  # cell size on screen
        left, top = self.offset
        screen_rect = self.screen.get_rect()

        for pos in self.world_cells:
            # Rect(x, y, width, height): x goes right, y goes down.
            # Round both edges (not the width) so neighbouring tiles line up without gaps.
            x0 = round(left + (pos.x - self.min_x) * size)
            y0 = round(top + (pos.y - self.min_y) * size)
            x1 = round(left + (pos.x - self.min_x + 1) * size)
            y1 = round(top + (pos.y - self.min_y + 1) * size)
            rect = pygame.Rect(x0, y0, x1 - x0, y1 - y0)
            if not screen_rect.colliderect(rect):
                continue  # off-screen: skip drawing it

            pygame.draw.rect(self.screen, "lightgray", rect)  # filled tile
            pygame.draw.rect(self.screen, "black", rect, width=1)  # 1px border

            if size >= 20:  # only draw numbers when they are large enough to read
                # Text is rendered to its own surface, then copied (blitted) onto the screen
                text = self.font.render(f"{self.values[pos]:.2f}", True, "black")
                self.screen.blit(text, text.get_rect(center=rect.center))

        pygame.display.flip()  # show everything drawn since the last flip

    def close(self):
        if self.screen is not None:
            pygame.quit()
            self.screen = None