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


