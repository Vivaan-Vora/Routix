"""Routix 2D environment generation module."""
from __future__ import annotations
import json, random
from collections import deque
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

@dataclass
class WarehouseEnvironment:
    """Grid environment state."""
    grid: np.ndarray
    start: tuple[int,int]
    goal: tuple[int,int]
    moving_obstacles: set[tuple[int,int]]
    def in_bounds(self, p: tuple[int,int]) -> bool:
        """Check bounds."""
        return 0 <= p[0] < self.grid.shape[0] and 0 <= p[1] < self.grid.shape[1]
    def is_obstacle(self, p: tuple[int,int]) -> bool:
        """Check blocked cell."""
        return self.grid[p]==1 or p in self.moving_obstacles
    def update_moving_obstacles(self, rng: random.Random) -> None:
        """Random walk dynamic obstacles."""
        out=set()
        for r,c in self.moving_obstacles:
            candidates=[]
            for dr,dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                n=(r+dr,c+dc)
                if self.in_bounds(n) and self.grid[n]==0 and n not in (self.start,self.goal): candidates.append(n)
            out.add(rng.choice(candidates) if candidates else (r,c))
        self.moving_obstacles=out

def bfs_path_exists(grid: np.ndarray, start: tuple[int,int], goal: tuple[int,int]) -> bool:
    """Connectivity check."""
    q=deque([start]); seen={start}
    while q:
        r,c=q.popleft()
        if (r,c)==goal: return True
        for dr,dc in [(-1,0),(1,0),(0,-1),(0,1)]:
            n=(r+dr,c+dc)
            if 0<=n[0]<grid.shape[0] and 0<=n[1]<grid.shape[1] and n not in seen and grid[n]==0:
                seen.add(n); q.append(n)
    return False

