"""Navigation scoring utilities for Routix."""
from __future__ import annotations
import numpy as np

# VNS combines path efficiency, smoothness, and obstacle avoidance.

def direction_changes(path: list[tuple[int,int]]) -> int:
    """Count direction changes."""
    if len(path) < 3:
        return 0
    changes = 0
    prev = (path[1][0]-path[0][0], path[1][1]-path[0][1])
    for i in range(2, len(path)):
        cur = (path[i][0]-path[i-1][0], path[i][1]-path[i-1][1])
        if cur != prev:
            changes += 1
        prev = cur
    return changes

def near_obstacle_count(path: list[tuple[int,int]], grid: np.ndarray, radius: int = 2) -> int:
    """Count steps near any obstacle."""
    out = 0
    for r, c in path:
        patch = grid[max(0,r-radius):min(grid.shape[0],r+radius+1), max(0,c-radius):min(grid.shape[1],c+radius+1)]
        if np.any(patch == 1):
            out += 1
    return out

