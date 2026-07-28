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

def generate_environment(  # Uses config seed when none is provided
grid_size: int=30, difficulty: str='medium', moving_obstacle_count: int=3, seed: int|None=None) -> WarehouseEnvironment:
    """Generate valid warehouse map."""
    rng=random.Random(seed); dens={'easy':0.2,'medium':0.35,'hard':0.5}; d=dens[difficulty]
    start=(1,1); goal=(grid_size-2,grid_size-2)
    while True:
        g=np.zeros((grid_size,grid_size),dtype=np.int32); g[0,:]=1; g[-1,:]=1; g[:,0]=1; g[:,-1]=1
        target=int(grid_size*grid_size*d); placed=0
        while placed<target:
            c=rng.randint(1,grid_size-2); sr=rng.randint(1,grid_size-4); span=rng.randint(grid_size//3,grid_size-2)
            for r in range(sr,min(grid_size-1,sr+span)):
                if g[r,c]==0:
                    g[r,c]=1; placed+=1
                    if placed>=target: break
        g[start]=0; g[goal]=0
        if bfs_path_exists(g,start,goal): break
    free=[(r,c) for r in range(1,grid_size-1) for c in range(1,grid_size-1) if g[r,c]==0 and (r,c) not in (start,goal)]
    rng.shuffle(free)
    return WarehouseEnvironment(g,start,goal,set(free[:moving_obstacle_count]))

