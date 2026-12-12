"""A transparent priority from 0 to 100: how serious, how many, how fast.

It uses fixed scales, not ranks among all alerts, so a score never changes when later alerts arrive.
The learned risk (risk_model.py) says how likely a recall follows; this says how bad it would be.
"""
import numpy as np
import pandas as pd

WEIGHTS = {"severe": 0.4, "volume": 0.3, "growth": 0.3}


def severity_score(severe_12m: pd.Series, complaints_12m: pd.Series, growth: pd.Series) -> pd.Series:
    """growth is -log10 of the chance of the recent count at the normal rate (6 = one in a million)."""
    severe = (severe_12m / complaints_12m.clip(lower=1) / 0.30).clip(0, 1)      # 30% with crash, fire or injury = full
    volume = (np.log1p(complaints_12m) / np.log1p(50)).clip(0, 1)               # 50 complaints a year = full
    speed = (growth / 6).clip(0, 1)
    return (100 * (WEIGHTS["severe"] * severe + WEIGHTS["volume"] * volume + WEIGHTS["growth"] * speed)).round(1)
