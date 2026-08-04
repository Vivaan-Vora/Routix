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

