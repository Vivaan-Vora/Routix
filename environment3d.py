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


