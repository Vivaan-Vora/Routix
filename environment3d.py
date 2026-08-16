"""Routix 3D warehouse environment generation with connectivity validation."""
from __future__ import annotations

import json
import random
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

Coord3D = tuple[int, int, int]


@dataclass
class WarehouseEnvironment3D:
    """Represents a voxel warehouse for 3D navigation."""

    grid: np.ndarray  # shape: (x, y, z)
    start: Coord3D
    goal: Coord3D
    moving_obstacles: set[Coord3D]

    def in_bounds(self, p: Coord3D) -> bool:
        """Return True if coordinate is in range."""
        x, y, z = p
        sx, sy, sz = self.grid.shape
        return 0 <= x < sx and 0 <= y < sy and 0 <= z < sz

    def is_obstacle(self, p: Coord3D) -> bool:
        """Return True when voxel is blocked."""
        return self.grid[p] == 1 or p in self.moving_obstacles

    def update_moving_obstacles(self, rng: random.Random) -> None:
        """Move dynamic obstacles in 6-connected directions."""
        dirs = [(-1,0,0),(1,0,0),(0,-1,0),(0,1,0),(0,0,-1),(0,0,1)]
        updated: set[Coord3D] = set()
        for p in self.moving_obstacles:
            options: list[Coord3D] = []
            for dx, dy, dz in dirs:
                n = (p[0] + dx, p[1] + dy, p[2] + dz)
                if not self.in_bounds(n):
                    continue
                if n in (self.start, self.goal):
                    continue
                if self.grid[n] == 0 and n not in self.moving_obstacles:
                    options.append(n)
            updated.add(rng.choice(options) if options else p)
        self.moving_obstacles = updated


def _neighbors(p: Coord3D, shape: tuple[int, int, int]) -> list[Coord3D]:
    """Return 6-connected neighbors in bounds."""
    x, y, z = p
    sx, sy, sz = shape
    out: list[Coord3D] = []
    for dx, dy, dz in [(-1,0,0),(1,0,0),(0,-1,0),(0,1,0),(0,0,-1),(0,0,1)]:
        n = (x + dx, y + dy, z + dz)
        if 0 <= n[0] < sx and 0 <= n[1] < sy and 0 <= n[2] < sz:
            out.append(n)
    return out


def bfs_path_exists_3d(grid: np.ndarray, start: Coord3D, goal: Coord3D) -> bool:
    """Check connectivity using 3D BFS."""
    q = deque([start])
    seen = {start}
    while q:
        cur = q.popleft()
        if cur == goal:
            return True
        for n in _neighbors(cur, grid.shape):
            if n in seen or grid[n] == 1:
                continue
            seen.add(n)
            q.append(n)
    return False


