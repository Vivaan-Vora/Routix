"""Deep Q-Network agent."""
from __future__ import annotations
import random
from collections import deque
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from environment import generate_environment
from sensors import get_sensor_vector
from logger import append_episode_log
from diagnostics import HealthState, update_health
from scorer import compute_vns
from pathfinder import astar, manhattan
from failure_logger import classify_failure
ACTIONS=[(-1,0),(1,0),(0,-1),(0,1)]

class DQN(nn.Module):
    """Feed-forward network for deep Q-value approximation."""
    def __init__(self):
        """Initialize MLP."""
        super().__init__(); self.net=nn.Sequential(nn.Linear(10,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,4))
    def forward(self,x):
        """Forward pass."""
        return self.net(x)

class DQNAgent:
    """DQN with replay and target model."""
    def __init__(self,cfg:dict):
        """Initialize model, optimizer, replay buffer."""
        self.cfg=cfg; self.model=DQN(); self.target=DQN(); self.target.load_state_dict(self.model.state_dict()); self.opt=optim.Adam(self.model.parameters(),lr=cfg['learning_rate']); self.loss=nn.MSELoss(); self.buf=deque(maxlen=cfg['buffer_size']); self.steps=0
    def choose_action(self,obs,eps,rng):
        """Epsilon-greedy action."""
        if rng.random()<eps: return rng.randrange(4)
        with torch.no_grad(): return int(torch.argmax(self.model(torch.tensor(obs,dtype=torch.float32).unsqueeze(0)),dim=1).item())
    def remember(self,t):
        """Store transition."""
        self.buf.append(t)
    def train_step(self):
        """Sample minibatch and update weights."""
        if len(self.buf)<self.cfg['batch_size']: return
        b=random.sample(list(self.buf),self.cfg['batch_size'])
        s=torch.tensor(np.array([x[0] for x in b]),dtype=torch.float32); a=torch.tensor([x[1] for x in b],dtype=torch.int64); r=torch.tensor([x[2] for x in b],dtype=torch.float32); ns=torch.tensor(np.array([x[3] for x in b]),dtype=torch.float32); d=torch.tensor([x[4] for x in b],dtype=torch.float32)
        q=self.model(s).gather(1,a.unsqueeze(1)).squeeze(1)
        with torch.no_grad(): t=r+(1-d)*self.cfg['gamma']*self.target(ns).max(1).values
        loss=self.loss(q,t); self.opt.zero_grad(); loss.backward(); self.opt.step(); self.steps+=1
        if self.steps%self.cfg['target_update_interval']==0: self.target.load_state_dict(self.model.state_dict())
    def save(self,path:Path):
        """Save model weights."""
        path.parent.mkdir(parents=True,exist_ok=True); torch.save(self.model.state_dict(),path)

