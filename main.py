"""CLI entry point for Routix."""
from __future__ import annotations
import argparse, json
from pathlib import Path
from environment import generate_environment, plot_environment
from sensors import visualize_sensor_rays
from pathfinder import astar, compare_algorithms, plot_path
from q_agent import train_q_agent, QLearningAgent
from dqn_agent import train_dqn_agent, DQNAgent
from logger import read_log, plot_metrics
from diagnostics import diagnostics_report, plot_health_curve
from scorer import print_vns_leaderboard
from analyzer import compute_edi, print_edi
from failure_logger import plot_failure_breakdown, plot_failure_heatmap
from benchmark import run_benchmark
from comparator import compare_agents
from visualizer import replay_from_log
from scorer import compute_vns
from pathfinder import manhattan
from sensors import get_sensor_vector
import torch
from environment3d import generate_environment_3d, plot_environment_3d
from pathfinder3d import astar3d, compare_algorithms_3d

def load_config(path: Path=Path('config.json')) -> dict:
    """Load JSON configuration."""
    return json.loads(path.read_text(encoding='utf-8'))

def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    p=argparse.ArgumentParser(description='Routix warehouse navigation simulator', epilog='See README.md for mode details.')
    p.add_argument('--mode',required=True,choices=['train-q','train-dqn','test','astar','benchmark','replay','diagnostics','score','analyze-env','failures','compare','test-3d','astar-3d'])
    p.add_argument('--difficulty',choices=['easy','medium','hard'],default=None)
    p.add_argument('--episodes',type=int,default=None)
    p.add_argument('--seed',type=int,default=42)
    return p.parse_args()

