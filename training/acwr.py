# -*- coding: utf-8 -*-
"""
ACWR (Acute:Chronic Workload Ratio) Computation
==========================================
Corresponding to paper section 3.1, equation (2):

    ACWR = Acute Load / Chronic Load

- Acute load: total training load of the most recent week (7 days)
  (AU = RPE x duration)
- Chronic load: average weekly load over the previous 4 weeks
- Safe range: 0.8 ~ 1.3 (below = undertraining, above = overtraining risk)
- Injury-risk threshold: > 1.5
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from config import ACWR_INJURY_THRESHOLD, ACWR_SAFE_HIGH, ACWR_SAFE_LOW
from utils import safe_div


def compute_acwr(acute_load: float, chronic_load: float) -> float:
    """Compute ACWR."""
    return safe_div(acute_load, chronic_load, default=1.0)


def rolling_weekly_loads(session_loads: List[float],
                         sessions_per_week: int = 5) -> List[float]:
    """Aggregate per-session loads into a list of weekly loads."""
    weekly = []
    for i in range(0, len(session_loads), sessions_per_week):
        weekly.append(float(np.sum(session_loads[i:i + sessions_per_week])))
    return weekly


def chronic_load(weekly_loads: List[float], week_index: int,
                 window: int = 4) -> float:
    """
    Compute chronic load: average load over the `window` weeks before the
    current week. week_index starts at 0.
    """
    start = max(0, week_index - window)
    hist = weekly_loads[start:week_index]
    if not hist:
        return float(np.mean(weekly_loads[:week_index + 1])) if weekly_loads else 0.0
    return float(np.mean(hist))


def acwr_series(weekly_loads: List[float]) -> List[float]:
    """Compute the full weekly ACWR series."""
    series = []
    for i in range(len(weekly_loads)):
        acute = weekly_loads[i]
        chronic = chronic_load(weekly_loads, i)
        series.append(compute_acwr(acute, chronic))
    return series


def classify_acwr(acwr: float) -> str:
    """
    ACWR status classification:
    - "low"    : < 0.8 (undertraining)
    - "safe"   : 0.8 ~ 1.3 (safe zone)
    - "high"   : 1.3 ~ 1.5 (approaching danger)
    - "danger" : > 1.5 (injury risk)
    """
    if acwr < ACWR_SAFE_LOW:
        return "low"
    if acwr <= ACWR_SAFE_HIGH:
        return "safe"
    if acwr <= ACWR_INJURY_THRESHOLD:
        return "high"
    return "danger"


def weekly_acwr_summary(weekly_loads: List[float]) -> Dict:
    """Output the weekly ACWR summary statistics."""
    series = acwr_series(weekly_loads)
    safe_count = sum(1 for v in series if ACWR_SAFE_LOW <= v <= ACWR_SAFE_HIGH)
    danger_count = sum(1 for v in series if v > ACWR_INJURY_THRESHOLD)
    return {
        "weekly_acwr": series,
        "mean_acwr": float(np.mean(series)) if series else 0.0,
        "cv_acwr": float(np.std(series) / (np.mean(series) + 1e-8)) if series else 0.0,
        "safe_week_count": safe_count,
        "safe_week_ratio": safe_count / len(series) if series else 0.0,
        "danger_week_count": danger_count,
        "max_acwr": float(max(series)) if series else 0.0,
    }
