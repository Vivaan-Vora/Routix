"""Routix training log writer and metrics plotting."""
from __future__ import annotations
import csv
from datetime import datetime
from pathlib import Path
import matplotlib.pyplot as plt

def append_episode_log(path: Path, row: dict) -> None:
    """Append episode metrics row."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fields=['episode','reward','steps','success','epsilon','final_health','degraded_events','critical_events','vns','path_efficiency_ratio','smoothness_ratio','obstacle_avoidance_ratio','failure_type','final_row','final_col']
    exists = path.exists()
    with path.open('a', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if not exists:
            w.writeheader()
        w.writerow(row)

def read_log(path: Path) -> list[dict]:
    """Read metrics CSV rows."""
    if not path.exists():
        return []
    with path.open('r', newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))

def _roll(values: list[int], window: int = 100) -> list[float]:
    """Rolling average helper."""
    out=[]
    for i in range(len(values)):
        seg = values[max(0,i-window+1):i+1]
        out.append(sum(seg)/len(seg))
    return out

