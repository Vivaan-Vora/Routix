"""Routix 3D pathfinding algorithms for voxel warehouse environments."""
from __future__ import annotations

import heapq
from collections import deque

from environment3d import WarehouseEnvironment3D

Coord3D = tuple[int, int, int]


def manhattan3d(a: Coord3D, b: Coord3D) -> int:
    """Compute 3D Manhattan distance."""
    return abs(a[0]-b[0]) + abs(a[1]-b[1]) + abs(a[2]-b[2])


def _neighbors(env: WarehouseEnvironment3D, p: Coord3D) -> list[Coord3D]:
    """Get valid 6-connected neighbors."""
    x, y, z = p
    out: list[Coord3D] = []
    for dx, dy, dz in [(-1,0,0),(1,0,0),(0,-1,0),(0,1,0),(0,0,-1),(0,0,1)]:
        n = (x + dx, y + dy, z + dz)
        if env.in_bounds(n) and not env.is_obstacle(n):
            out.append(n)
    return out


def _reconstruct(came: dict[Coord3D, Coord3D], cur: Coord3D) -> list[Coord3D]:
    """Reconstruct path from predecessor map."""
    path = [cur]
    while cur in came:
        cur = came[cur]
        path.append(cur)
    path.reverse()
    return path


