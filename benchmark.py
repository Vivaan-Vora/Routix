"""Routix benchmark runner."""
from __future__ import annotations
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import matplotlib.pyplot as plt
from environment import generate_environment
from pathfinder import astar, bfs, dijkstra
from analyzer import compute_edi
from scorer import compute_vns, print_vns_leaderboard

