"""Tabular Q-learning agent with epsilon-greedy exploration."""
from __future__ import annotations
import json, random
from pathlib import Path
import numpy as np
from environment import generate_environment
from sensors import get_sensor_vector
from logger import append_episode_log
from diagnostics import HealthState, update_health
from scorer import compute_vns
from pathfinder import astar, manhattan
from failure_logger import classify_failure
ACTIONS=[(-1,0),(1,0),(0,-1),(0,1)]

