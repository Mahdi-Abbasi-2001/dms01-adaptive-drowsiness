"""Shared loading + causal feature engineering for DMS-01 probes."""
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, f1_score, roc_curve
from sklearn.ensemble import HistGradientBoostingClassifier

PATH = '/run/media/mahdi/dev/kitonext/data/dms01/eye_features.csv'
FPS = 30  # NTHU-DDD style video; windows below in frames


def load():
    d = pd.read_csv(PATH)
    p = d.image_name.str.replace('.jpg', '', regex=False).str.split('_', expand=True)
    d['drv'] = p[0]; d['gl'] = p[1]; d['sc'] = p[2]; d['fr'] = p[3].astype(int)
    d['seq'] = d.drv + '_' + d.gl + '_' + d.sc
    d = d.sort_values(['seq', 'fr']).reset_index(drop=True)
    return d


def _runlen(closed, seq):
    """current consecutive closed-run length (causal)."""
    out = np.zeros(len(closed)); c = 0; prev = None
    for i, (x, s) in enumerate(zip(closed, seq)):
        if s != prev: c = 0; prev = s
        c = c + 1 if x else 0
        out[i] = c
    return out


def signal_feats(d, s, thr_list, prefix, wins=(15, 30, 90, 300, 900)):
    """Causal features of signal s (pd.Series aligned with d), within-sequence."""
    g = s.groupby(d.seq)
    F = {f'{prefix}v': s}
    for k in (1, 5, 15, 30):
        F[f'{prefix}d{k}'] = s - g.shift(k)
    for w in wins:
        r = g.rolling(w, min_periods=1)
        F[f'{prefix}m{w}'] = r.mean().reset_index(level=0, drop=True)
        F[f'{prefix}s{w}'] = r.std().reset_index(level=0, drop=True)
        F[f'{prefix}mn{w}'] = r.min().reset_index(level=0, drop=True)
        F[f'{prefix}q10_{w}'] = r.quantile(0.1).reset_index(level=0, drop=True)
        F[f'{prefix}q50_{w}'] = r.quantile(0.5).reset_index(level=0, drop=True)
        F[f'{prefix}q90_{w}'] = r.quantile(0.9).reset_index(level=0, drop=True)
    # slope over window (lagged mean difference)
    for w in [x for x in (30, 90, 300) if x in wins]:
        F[f'{prefix}slope{w}'] = F[f'{prefix}m{w}'] - F[f'{prefix}m{w}'].groupby(d.seq).shift(w)
    for j, thr in enumerate(thr_list):
        closed = (s < thr).astype(float)
        cg = closed.groupby(d.seq)
        onset = ((closed == 1) & (cg.shift(1).fillna(0) == 0)).astype(float)
        og = onset.groupby(d.seq)
        rl = pd.Series(_runlen(closed.values, d.seq.values), index=d.index)
        F[f'{prefix}run{j}'] = rl
        for w in (30, 90, 300, 900, 1800):
            perc = cg.rolling(w, min_periods=1).mean().reset_index(level=0, drop=True)
            nb = og.rolling(w, min_periods=1).sum().reset_index(level=0, drop=True)
            F[f'{prefix}perclos{j}_{w}'] = perc
            F[f'{prefix}blinkrate{j}_{w}'] = nb / w * FPS * 60  # per minute
            F[f'{prefix}blinkdur{j}_{w}'] = perc * w / np.maximum(nb, 1)  # mean closed frames per blink
            F[f'{prefix}maxrun{j}_{w}'] = rl.groupby(d.seq).rolling(w, min_periods=1).max().reset_index(level=0, drop=True)
            # long closures (>= 0.5 s) fraction
            lc = (rl >= FPS // 2).astype(float)
            F[f'{prefix}longcl{j}_{w}'] = lc.groupby(d.seq).rolling(w, min_periods=1).mean().reset_index(level=0, drop=True)
    return pd.DataFrame(F)


def causal_baselines(d):
    """Self-calibration from past observations of the same sequence only."""
    g = d.ear.groupby(d.seq)
    exp_q90 = g.expanding(min_periods=1).quantile(0.9).reset_index(level=0, drop=True)
    roll_q90 = g.rolling(1800, min_periods=1).quantile(0.9).reset_index(level=0, drop=True)
    exp_med = g.expanding(min_periods=1).median().reset_index(level=0, drop=True)
    return exp_q90, roll_q90, exp_med


def oracle_z(d):
    m = d.groupby('drv').ear.transform('mean'); sd = d.groupby('drv').ear.transform('std')
    return (d.ear - m) / sd


def build_all(d):
    raw = signal_feats(d, d.ear, [0.18, 0.21, 0.24], 'r_')
    eq90, rq90, emed = causal_baselines(d)
    ratio = d.ear / eq90
    ratio2 = d.ear / rq90
    cal = signal_feats(d, ratio, [0.65, 0.75, 0.85], 'c_')
    cal2 = signal_feats(d, ratio2, [0.75], 'c2_', wins=(30, 300, 900))
    calx = pd.DataFrame({'base_q90_exp': eq90, 'base_q90_roll': rq90, 'base_med_exp': emed})
    z = oracle_z(d)
    orc = signal_feats(d, z, [-2.5, -1.5, -0.75], 'o_')
    return {'raw': raw, 'cal': pd.concat([cal, cal2, calx], axis=1), 'orc': orc}


def hgb(seed=0):
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                          min_samples_leaf=200, l2_regularization=1.0, random_state=seed)


def rec_at_far(y, p, far=0.05):
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.interp(far, fpr, tpr))


def metrics(y, p, thr=0.5):
    return dict(auc=roc_auc_score(y, p), rec5=rec_at_far(y, p, 0.05),
                mf1=f1_score(y, (p >= thr).astype(int), average='macro'))
