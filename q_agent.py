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

class QLearningAgent:
    """Q-table agent keyed by rounded sensor vectors."""
    def __init__(self, action_count:int, alpha:float, gamma:float, epsilon:float) -> None:
        """Initialize agent."""
        self.action_count=action_count; self.alpha=alpha; self.gamma=gamma; self.epsilon=epsilon; self.q_table={}
    def _state_key(self, obs: np.ndarray) -> str:
        """Build rounded state key."""
        return str(tuple(np.round(obs,1).tolist()))
    def _get_q(self, key: str) -> list[float]:
        """Get Q row."""
        if key not in self.q_table: self.q_table[key]=[0.0]*self.action_count
        return self.q_table[key]
    def choose_action(self, obs: np.ndarray, rng: random.Random) -> int:
        """Epsilon-greedy action."""
        if rng.random() < self.epsilon: return rng.randrange(self.action_count)
        return int(np.argmax(self._get_q(self._state_key(obs))))
    def update(self, s: np.ndarray, a:int, r:float, sn: np.ndarray, done: bool) -> None:
        """Bellman update."""
        q=self._get_q(self._state_key(s)); nq=self._get_q(self._state_key(sn)); target=r if done else r+self.gamma*max(nq); q[a]+=self.alpha*(target-q[a])
    def save(self, path: Path) -> None:
        """Save Q table JSON."""
        path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(self.q_table),encoding='utf-8')
    def load(self, path: Path) -> None:
        """Load Q table JSON."""
        if path.exists(): self.q_table=json.loads(path.read_text(encoding='utf-8'))

