"""Routix environment difficulty analysis and reliability metrics."""
from __future__ import annotations
from environment import WarehouseEnvironment
from pathfinder import astar, manhattan

def _walkable_neighbors(grid, r: int, c: int) -> int:
    """Count free 4-neighbors."""
    n = 0
    for dr,dc in [(-1,0),(1,0),(0,-1),(0,1)]:
        rr,cc = r+dr,c+dc
        if 0<=rr<grid.shape[0] and 0<=cc<grid.shape[1] and grid[rr,cc]==0:
            n += 1
    return n

