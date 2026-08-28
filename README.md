# Routix

A warehouse navigation simulator for 2D grids and 3D voxel layouts. It runs classical pathfinding (A*) and reinforcement learning agents (tabular Q-learning and DQN) on generated warehouse maps, then logs and scores how they perform.

Built with Python, NumPy, PyTorch, and Matplotlib.

<p align="center">
  <img src="examples/layout-comparison.png" alt="Grid and voxel layouts" width="75%" />
</p>

## Features

- 2D grid environments with moving obstacles and easy / medium / hard difficulty
- 3D voxel environments with connectivity checks so every map is solvable
- Simulated sensors for both 2D and 3D
- A* pathfinding in 2D and 3D
- Q-learning and DQN agents trained on generated maps
- Benchmarking, scoring, diagnostics, and failure logging

## Running It

```bash
pip install -r requirements.txt
python main.py --mode astar --difficulty medium
python main.py --mode train-q --episodes 100
python main.py --mode train-dqn --episodes 100
python main.py --mode astar-3d
python main.py --mode benchmark
```

Other modes: `test`, `replay`, `diagnostics`, `score`, `analyze-env`, `failures`, `compare`, `test-3d`. Use `--seed` for reproducible maps.

## Project Layout

```text
main.py                     # CLI entry point
environment.py / environment3d.py   # map generation
sensors.py / sensors3d.py           # sensor simulation
pathfinder.py / pathfinder3d.py     # A*
q_agent.py, dqn_agent.py            # RL agents
benchmark.py, scorer.py, comparator.py
diagnostics.py, analyzer.py, failure_logger.py
logger.py, visualizer.py
config.json                 # all settings
```

## Configuration

`config.json` holds the environment settings (2D and 3D), training hyperparameters, diagnostics thresholds, scoring weights, and output paths. The `environment_3d` section sets voxel size, difficulty, and number of moving obstacles.

<p align="center">
  <img src="examples/layout-grid.png" alt="Grid layout" width="45%" />
  <img src="examples/layout-voxel.png" alt="Voxel layout" width="45%" />
</p>
