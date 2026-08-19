"""Routix 3D voxel sensor ray simulation."""
from __future__ import annotations

import math
import numpy as np

from environment3d import WarehouseEnvironment3D

Coord3D = tuple[int, int, int]

RAY_DIRS_3D = [
    (1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1),
    (1,1,0),(-1,1,0),(1,-1,0),(-1,-1,0),
    (1,0,1),(-1,0,1),(1,0,-1),(-1,0,-1),
]


def _cast_ray_3d(env: WarehouseEnvironment3D, pos: Coord3D, direction: Coord3D, max_range: int) -> float:
    """Cast one 3D ray and return normalized hit distance."""
    for step in range(1, max_range + 1):
        p = (pos[0] + direction[0] * step, pos[1] + direction[1] * step, pos[2] + direction[2] * step)
        if not env.in_bounds(p) or env.is_obstacle(p):
            return step / max_range
    return 1.0


