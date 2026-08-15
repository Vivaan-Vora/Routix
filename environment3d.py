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

