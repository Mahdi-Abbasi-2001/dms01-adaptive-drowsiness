"""Causal multi-scale features of an EAR-like signal (ported from the probe code).

Everything is computed within a stream (``sid``) from past and current frames only.
"""
import numpy as np
import pandas as pd

from .data import FPS

RAW_WINS = (15, 30, 90, 300, 900)
RAW_THR = (0.18, 0.21, 0.24)
CAL_THR = (0.65, 0.75, 0.85)
EVENT_WINS = (30, 90, 300, 900, 1800)


def _runlen(closed, sid):
    """Current consecutive closed-run length (causal), vectorised."""
    c = closed.astype(np.int64)
    new = np.r_[True, sid[1:] != sid[:-1]]
    brk = (c == 0) | new
    grp = np.cumsum(brk)
    cs = pd.Series(c).groupby(grp).cumsum().to_numpy()
    return cs.astype(float)


def signal_feats(df, s, thr_list, prefix, wins=RAW_WINS, event_wins=EVENT_WINS):
    sid = df.sid.to_numpy()
    g = s.groupby(df.sid, sort=False)
    F = {f'{prefix}v': s}
    for k in (1, 5, 15, 30):
        F[f'{prefix}d{k}'] = s - g.shift(k)
    for w in wins:
        r = g.rolling(w, min_periods=1)
        F[f'{prefix}m{w}'] = r.mean().reset_index(level=0, drop=True)
        F[f'{prefix}s{w}'] = r.std().reset_index(level=0, drop=True)
        F[f'{prefix}mn{w}'] = r.min().reset_index(level=0, drop=True)
        for q in (0.1, 0.5, 0.9):
            F[f'{prefix}q{int(q*100)}_{w}'] = r.quantile(q).reset_index(level=0, drop=True)
    for w in [x for x in (30, 90, 300) if x in wins]:
        F[f'{prefix}slope{w}'] = F[f'{prefix}m{w}'] - F[f'{prefix}m{w}'].groupby(df.sid, sort=False).shift(w)
    for j, thr in enumerate(thr_list):
        closed = (s < thr).astype(float)
        cg = closed.groupby(df.sid, sort=False)
        onset = ((closed == 1) & (cg.shift(1).fillna(0) == 0)).astype(float)
        og = onset.groupby(df.sid, sort=False)
        rl = pd.Series(_runlen(closed.to_numpy(), sid), index=df.index)
        F[f'{prefix}run{j}'] = rl
        lc = (rl >= FPS // 2).astype(float)
        for w in event_wins:
            perc = cg.rolling(w, min_periods=1).mean().reset_index(level=0, drop=True)
            nb = og.rolling(w, min_periods=1).sum().reset_index(level=0, drop=True)
            F[f'{prefix}perclos{j}_{w}'] = perc
            F[f'{prefix}blinkrate{j}_{w}'] = nb / w * FPS * 60
            F[f'{prefix}blinkdur{j}_{w}'] = perc * w / np.maximum(nb, 1)
            F[f'{prefix}maxrun{j}_{w}'] = rl.groupby(df.sid, sort=False).rolling(w, min_periods=1).max().reset_index(level=0, drop=True)
            F[f'{prefix}longcl{j}_{w}'] = lc.groupby(df.sid, sort=False).rolling(w, min_periods=1).mean().reset_index(level=0, drop=True)
    out = pd.DataFrame(F, index=df.index)
    return out.astype(np.float32)


def quality_feats(df):
    return pd.DataFrame({'qf_q': df.q, 'qf_gap': np.minimum(df.gap, 900)}, index=df.index).astype(np.float32)


def raw_features(df):
    """Static-anchor inputs: raw EAR features + data-quality features."""
    return pd.concat([signal_feats(df, df.ear_c, RAW_THR, 'r_'), quality_feats(df)], axis=1)


def calibrated_features(df):
    """Self-calibrated features: EAR relative to the driver's tracked open-eye baseline.

    Requires columns ``cal_b`` (open-eye baseline), ``cal_c`` (closed level), ``cal_w``."""
    r = df.ear_c / df.cal_b.clip(lower=0.05)
    span = np.maximum(df.cal_b - df.cal_c, 0.03)
    o = ((df.ear_c - df.cal_c) / span).clip(-0.5, 1.5)
    F = signal_feats(df, r, CAL_THR, 'c_', wins=(15, 30, 90, 300), event_wins=(90, 300, 900))
    O = signal_feats(df, o, (0.3, 0.5), 'o_', wins=(30, 300), event_wins=(300, 900))
    X = pd.DataFrame({'cal_b': df.cal_b, 'cal_c': df.cal_c, 'cal_w': df.cal_w}, index=df.index)
    return pd.concat([F, O, X.astype(np.float32), _blink_rel(F, df.cal_br.to_numpy(float) if 'cal_br' in df else None, df.index)], axis=1)


def _blink_rel(F, br, index):
    """Blink rate relative to the driver's own normal (calibrator ``cal_br``), the personalised replacement for
    absolute blink counts (which the adaptive model does not use, see pipeline.MAIN_DROP)."""
    br = np.full(len(index), 15.0) if br is None else np.maximum(br, 2.0)
    return pd.DataFrame({f'br_rel{w}': F[f'c_blinkrate1_{w}'].to_numpy(float) / br for w in (300, 900)},
                        index=index).astype(np.float32)


def invariant_features(df, win=900, q=0.9):
    """Eye-size invariant features: EAR relative to its own past open-eye level
    (rolling ``q`` quantile over ``win`` frames within the session; ``win=None`` means
    the whole session so far). This is the label-free self-calibration signal."""
    key = 'session' if 'session' in df else 'sid'
    g = df.groupby(key, sort=False).ear_c
    if win is None:
        lvl = g.transform(lambda x: x.expanding(min_periods=1).quantile(q))
    else:
        lvl = g.transform(lambda x: x.rolling(win, min_periods=1).quantile(q))
    r = df.ear_c / lvl.clip(lower=0.05)
    F = signal_feats(df, r, CAL_THR, 'i_', wins=(15, 30, 90, 300), event_wins=(90, 300, 900))
    F['i_level'] = lvl.astype(np.float32)
    return pd.concat([F, quality_feats(df)], axis=1)


# ---------------------------------------------------------------------------------------------
# Tail versions for live use: the same features, computed only for the last k rows of one
# stream (windows ending at each of those rows). Identical definitions; used by dms01/live.py.

def _roll_tail(x, k, w, fn):
    """fn over windows x[max(0,i-w+1):i+1] for the last k rows (min_periods=1 semantics)."""
    n = len(x)
    pad = np.r_[np.full(w - 1, np.nan), x]
    win = np.lib.stride_tricks.sliding_window_view(pad, w)[n - k:]
    with np.errstate(all='ignore'):
        return fn(win)


def _cummean_tail(v, k, w):
    n = len(v)
    cs = np.r_[0.0, np.cumsum(v)]
    i = np.arange(n - k, n)
    lo = np.maximum(0, i - w + 1)
    return (cs[i + 1] - cs[lo]) / (i + 1 - lo)


def _cumsum_tail(v, k, w):
    n = len(v)
    cs = np.r_[0.0, np.cumsum(v)]
    i = np.arange(n - k, n)
    return cs[i + 1] - cs[np.maximum(0, i - w + 1)]


def signal_feats_tail(x, k, thr_list, prefix, wins=RAW_WINS, event_wins=EVENT_WINS):
    import warnings
    x = np.asarray(x, float)
    n = len(x)
    i = np.arange(n - k, n)
    F = {f'{prefix}v': x[i]}
    for d in (1, 5, 15, 30):
        F[f'{prefix}d{d}'] = np.where(i - d >= 0, x[i] - x[np.maximum(i - d, 0)], np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for w in wins:
            F[f'{prefix}m{w}'] = _cummean_tail(x, k, w)
            F[f'{prefix}s{w}'] = _roll_tail(x, k, w, lambda a: np.nanstd(a, axis=1, ddof=1))
            F[f'{prefix}mn{w}'] = _roll_tail(x, k, w, lambda a: np.nanmin(a, axis=1))
            qs = _roll_tail(x, k, w, lambda a: np.nanquantile(a, [0.1, 0.5, 0.9], axis=1))
            for j, q in enumerate((0.1, 0.5, 0.9)):
                F[f'{prefix}q{int(q*100)}_{w}'] = qs[j]
        for w in [z for z in (30, 90, 300) if z in wins]:
            mean_all = _cummean_tail(x, n, w)                      # rolling mean for every row
            prev = np.where(i - w >= 0, mean_all[np.maximum(i - w, 0)], np.nan)
            F[f'{prefix}slope{w}'] = F[f'{prefix}m{w}'] - prev
    for j, thr in enumerate(thr_list):
        closed = (x < thr).astype(float)
        onset = ((closed == 1) & (np.r_[0.0, closed[:-1]] == 0)).astype(float)
        rl = _runlen(closed, np.zeros(n))
        F[f'{prefix}run{j}'] = rl[i]
        lc = (rl >= FPS // 2).astype(float)
        for w in event_wins:
            perc = _cummean_tail(closed, k, w)
            nb = _cumsum_tail(onset, k, w)
            F[f'{prefix}perclos{j}_{w}'] = perc
            F[f'{prefix}blinkrate{j}_{w}'] = nb / w * FPS * 60
            F[f'{prefix}blinkdur{j}_{w}'] = perc * w / np.maximum(nb, 1)
            F[f'{prefix}maxrun{j}_{w}'] = _roll_tail(rl, k, w, lambda a: np.nanmax(a, axis=1))
            F[f'{prefix}longcl{j}_{w}'] = _cummean_tail(lc, k, w)
    return pd.DataFrame(F).astype(np.float32)


def raw_features_tail(df, k):
    F = signal_feats_tail(df.ear_c.to_numpy(), k, RAW_THR, 'r_')
    Q = pd.DataFrame({'qf_q': df.q.to_numpy()[-k:], 'qf_gap': np.minimum(df.gap.to_numpy()[-k:], 900)}).astype(np.float32)
    return pd.concat([F, Q], axis=1)


def calibrated_features_tail(df, k):
    b, c, e = df.cal_b.to_numpy(float), df.cal_c.to_numpy(float), df.ear_c.to_numpy(float)
    r = e / np.maximum(b, 0.05)
    span = np.maximum(b - c, 0.03)
    o = np.clip((e - c) / span, -0.5, 1.5)
    F = signal_feats_tail(r, k, CAL_THR, 'c_', wins=(15, 30, 90, 300), event_wins=(90, 300, 900))
    O = signal_feats_tail(o, k, (0.3, 0.5), 'o_', wins=(30, 300), event_wins=(300, 900))
    X = pd.DataFrame({'cal_b': b[-k:], 'cal_c': c[-k:], 'cal_w': df.cal_w.to_numpy(float)[-k:]}).astype(np.float32)
    br = df.cal_br.to_numpy(float)[-k:] if 'cal_br' in df else None
    return pd.concat([F, O, X, _blink_rel(F, br, F.index)], axis=1)
