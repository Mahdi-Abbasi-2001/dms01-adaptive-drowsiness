"""Real-world benchmark on webcam sessions recorded with the live page ("Record a test session").

Each CSV holds the browser's per-frame EAR with the user's own label (0 = alert, 1 = acting
drowsy). The session is resampled to the 30 fps time base exactly as the live server does and
scored by the trained system with and without adaptation. Reported, industry-style:
  * warning episodes per hour while the user is alert (level 1 = CHECK DRIVER, level 2 = ALARM)
  * share of alert time with a warning
  * drowsy episodes detected, and the delay to the first warning / alarm

Usage: python3 eval_webcam.py data/webcam/*.csv [--model models/dms01_system.pkl]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from dms01.decision import decide
from dms01.headpose import apply_gate
from dms01.pipeline import DMSSystem

FPS = 30

ap = argparse.ArgumentParser()
ap.add_argument('files', nargs='+')
ap.add_argument('--model', default='models/dms01_system.pkl')
ap.add_argument('--out', help='also save the table as CSV')
ap.add_argument('--no-headpose', dest='headpose', action='store_false', help='ignore the pitch column')
a = ap.parse_args()
S = DMSSystem.load(a.model)


def to_grid(rec):
    """Resample to 30 fps like the live server: nearest sample, gaps > 0.1 s become missing. Returns the model input
    (looking-down frames skipped, as live), the labels and looking-down flags of all frames, and the kept-frame mask."""
    t = rec.t_s.to_numpy(float)
    e = pd.to_numeric(rec.ear, errors='coerce').to_numpy(float)
    y = rec.label_user.to_numpy(float)
    g = np.arange(t[0], t[-1], 1 / FPS)
    idx = np.clip(np.searchsorted(t, g), 1, len(t) - 1)
    near = np.where(np.abs(t[idx - 1] - g) < np.abs(t[idx] - g), idx - 1, idx)
    ear = e[near].copy()
    far = np.abs(t[near] - g) > 0.1
    ear[far] = np.nan
    skip, down = np.zeros(len(g), bool), np.zeros(len(g), bool)
    if 'pitch' in rec and a.headpose:                  # same head-pose gate as the live server
        pitch = pd.to_numeric(rec.pitch, errors='coerce').to_numpy(float)[near]
        pitch[far] = np.nan
        skip, down = apply_gate(ear, pitch)
    keep = ~skip
    df = pd.DataFrame(dict(sid='webcam', drv='webcam', gl='', sc='', t=np.arange(keep.sum()), ear=ear[keep],
                           label=y[near][keep], session='webcam'))
    return df, y[near], down, keep


def episodes(flag):
    f = np.r_[0, np.asarray(flag, int), 0]
    return list(zip(np.flatnonzero(np.diff(f) == 1), np.flatnonzero(np.diff(f) == -1)))


def score(o, y, down, keep):
    alert = y == 0
    hours = alert.sum() / FPS / 3600
    r = {}
    for lvl, col in (('L1', 'warn'), ('L2', 'alarm')):
        w = np.zeros(len(y), bool)                     # looking-down frames are not scored: no drowsiness warning
        w[keep] = o[col].to_numpy().astype(bool)
        n_alert_ep = sum(1 for s, e in episodes(w) if alert[s:e].mean() > 0.5)
        r[f'{lvl}_per_hour_alert'] = n_alert_ep / hours if hours > 0 else np.nan
        r[f'{lvl}_time_share_alert'] = float(w[alert].mean()) if alert.any() else np.nan
        det, lat = [], []
        for s, e in episodes(y == 1):
            hit = np.flatnonzero(w[s:e])
            det.append(len(hit) > 0)
            if len(hit):
                lat.append(hit[0] / FPS)
        r[f'{lvl}_drowsy_detected'] = float(np.mean(det)) if det else np.nan
        r[f'{lvl}_median_delay_s'] = float(np.median(lat)) if lat else np.nan
    r['looking_down_share'] = float(down.mean())
    return r


rows = []
for f in a.files:
    rec = pd.read_csv(f)
    df, y, down, keep = to_grid(rec)
    for adapt in (True, False):
        o, _ = S.predict(df, adapt=adapt)
        o = decide(o if adapt else o.assign(cal_w=1.0), S.decision)
        rows.append(dict(file=Path(f).name, adaptation='on' if adapt else 'off',
                         minutes=len(y) / FPS / 60, alert_min=(y == 0).sum() / FPS / 60, **score(o, y, down, keep)))
R = pd.DataFrame(rows)
if a.out:
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    R.to_csv(a.out, index=False)
pd.set_option('display.width', 200)
print(R.round(2).to_string(index=False))
print('\nTotals (adaptation on):')
on = R[R.adaptation == 'on']
for lvl in ('L1', 'L2'):
    print(f'  {lvl}: {on[f"{lvl}_per_hour_alert"].mean():.1f} warning episodes per alert hour, '
          f'{on[f"{lvl}_time_share_alert"].mean():.0%} of alert time; drowsy episodes detected '
          f'{on[f"{lvl}_drowsy_detected"].mean():.0%}, median delay {on[f"{lvl}_median_delay_s"].median():.1f} s')
