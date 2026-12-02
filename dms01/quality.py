"""Input quality: validity mask, hold-last cleaning and a causal quality score."""
import numpy as np
import pandas as pd

EAR_MIN, EAR_MAX = 0.02, 0.6
SPIKE_MARGIN = 0.15      # upward outlier above recent open-eye level
Q_WIN = 60               # quality score window (2 s at 30 fps)


def clean(df):
    """Add ``valid``, ``ear_c`` (hold-last cleaned EAR) and ``q`` (quality score).

    All operations are causal (past frames of the same stream only)."""
    df = df.copy()
    g = df.groupby('sid', sort=False)
    ear = df.ear
    in_range = ear.between(EAR_MIN, EAR_MAX)
    # upward spike: far above the recent (past-only) 90th percentile
    prev_q90 = g.ear.transform(lambda s: s.shift(1).rolling(300, min_periods=30).quantile(0.9))
    spike = (ear > prev_q90 + SPIKE_MARGIN).fillna(False)
    valid = in_range & ~spike
    df['valid'] = valid.astype(float)
    held = ear.where(valid)
    df['ear_c'] = held.groupby(df.sid, sort=False).ffill()
    # streams that start invalid: back-fill is not causal, so use a neutral value
    df['ear_c'] = df.ear_c.fillna(0.27)
    # causal 3-frame median: removes single-frame landmark jitter, keeps blinks (3-6 frames)
    df['ear_c'] = df.groupby('sid', sort=False).ear_c.transform(lambda x: x.rolling(3, min_periods=1).median())
    df['q'] = df.groupby('sid', sort=False).valid.transform(
        lambda s: s.rolling(Q_WIN, min_periods=1).mean())
    # frames since last valid observation (gap length so far)
    inv = (1 - df.valid)
    blk = (df.valid == 1).groupby(df.sid, sort=False).cumsum()
    df['gap'] = inv.groupby([df.sid, blk], sort=False).cumsum()
    return df
