"""Routix policy comparator for Q-learning and DQN agents."""
from __future__ import annotations
from datetime import datetime
from pathlib import Path
import matplotlib.pyplot as plt
import torch
from environment import generate_environment
from pathfinder import astar
from q_agent import QLearningAgent, ACTIONS
from dqn_agent import DQNAgent
from sensors import get_sensor_vector
from scorer import compute_vns

def _rollout(agent: QLearningAgent, env, max_steps: int) -> dict:
    """Roll out one greedy episode."""
    pos=env.start; path=[pos]; reward=0.0; collisions=0
    for _ in range(max_steps):
        s=get_sensor_vector(env,pos)
        a=int(max(range(4), key=lambda i: agent._get_q(agent._state_key(s))[i]))
        dr,dc=ACTIONS[a]; n=(pos[0]+dr,pos[1]+dc)
        if not env.in_bounds(n) or env.is_obstacle(n):
            collisions+=1; reward-=10; n=pos
        elif n==env.goal:
            reward+=100; path.append(n); return {'path':path,'reward':reward,'collisions':collisions,'success':True}
        else:
            reward-=1
        pos=n; path.append(pos)
    return {'path':path,'reward':reward,'collisions':collisions,'success':False}

def _rollout_dqn(agent: DQNAgent, env, max_steps: int) -> dict:
    """Roll out one greedy episode for a DQN agent."""
    pos=env.start; path=[pos]; reward=0.0; collisions=0
    for _ in range(max_steps):
        s=get_sensor_vector(env,pos)
        with torch.no_grad():
            a=int(torch.argmax(agent.model(torch.tensor(s,dtype=torch.float32).unsqueeze(0)),dim=1).item())
        dr,dc=ACTIONS[a]; n=(pos[0]+dr,pos[1]+dc)
        if not env.in_bounds(n) or env.is_obstacle(n):
            collisions+=1; reward-=10; n=pos
        elif n==env.goal:
            reward+=100; path.append(n); return {'path':path,'reward':reward,'collisions':collisions,'success':True}
        else:
            reward-=1
        pos=n; path.append(pos)
    return {'path':path,'reward':reward,'collisions':collisions,'success':False}

