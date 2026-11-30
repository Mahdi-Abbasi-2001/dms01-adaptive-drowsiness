"""Build the web app pages from the evaluation results: demo/index.html and demo/replay.html.

Replays held-out-driver sessions frame by frame (10 fps view) and shows EAR with the
self-calibrated baseline, drowsiness probability (adaptive vs static), uncertainty,
warning state, adaptation status / calibration parameters and the warning history.

Usage: python3 make_demo.py [--results results/full] [--step 5]
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from dms01.calibrator import STATUS_NAMES
from dms01.decision import STATE_NAMES

ap = argparse.ArgumentParser()
ap.add_argument('--results', default='results/full')
ap.add_argument('--out', default='demo')
ap.add_argument('--step', type=int, default=3, help='frame subsampling for the view (3 -> 10 fps)')
a = ap.parse_args()
R = Path(a.results)

streams = []


def add(title, o, events=()):
    o = o.reset_index(drop=True)
    idx = np.arange(0, len(o), a.step)
    s = o.iloc[idx]
    f = lambda c, nd=4: [None if (v is None or (isinstance(v, float) and np.isnan(v))) else round(float(v), nd) for v in s[c]]
    ev = []
    for e in events:
        if e.get('session') in (None, o.session.iloc[0] if 'session' in o else None) or 'session' not in e:
            ev.append(dict(t=round(e['t'] / 30, 1), kind=e['kind'], profile=e.get('profile')))
    # full 30 fps tracks for the animated eyes (compact: EAR in thousandths, states as digit strings)
    ear30 = [-1 if np.isnan(v) else int(round(v * 1000)) for v in o.ear.to_numpy(float)]
    state30 = ''.join(str(int(v)) for v in o.state)
    y30 = ''.join('-' if np.isnan(v) else str(int(v)) for v in o.label.to_numpy(float))
    streams.append(dict(
        step=a.step, ear30=ear30, state30=state30, y30=y30,
        title=title, t=[round(i / 30, 2) for i in idx],
        ear=f('ear'), b=f('cal_b'), c=f('cal_c'), w=f('cal_w', 3), p=f('p', 3), ps=f('p_smooth', 3),
        pst=f('p_static_sys', 3) if 'p_static_sys' in s else f('p_static', 3),
        u=f('uncertainty', 3), y=f('label', 0), state=[int(v) for v in s.state],
        status=[int(v) for v in s.cal_status], profile=[int(v) for v in s.cal_profile],
        src=[str(v) for v in (s.src if 'src' in s else s.sid)], events=ev))


P = pickle.load(open(R / 'preds_lodo.pkl', 'rb'))
labels = {'D01_new_driver': 'new driver', 'D02_start_drowsy': 'starts drowsy',
          'D04_long_drowsy': 'long drowsiness', 'D03_gradual_drift': 'gradual drift (glasses on/off join)'}


def keep(code, sess):
    """A curated set of sessions so the HTML stays small."""
    if code == 'D01_new_driver':
        return True                                   # one session per driver and glasses condition
    if code == 'D02_start_drowsy':
        return 'drowsyfirst' in sess
    if code == 'D03_gradual_drift':
        return 'join' in sess
    return code == 'D04_long_drowsy'


for (drv, code), o in sorted(P.items(), key=lambda kv: (kv[0][1], kv[0][0])):
    for sess, g in o.groupby('session', sort=False):
        if keep(code, sess):
            add(f'{code.split("_")[0]} {labels.get(code, code)} - driver {drv} ({sess})', g)
pp = R / 'preds_pairs.pkl'
if pp.exists():
    PP = pickle.load(open(pp, 'rb'))
    if 'pair' in PP:
        title, o, ev = PP['pair']
        add(f'D06 returning driver - {title}', o.assign(session=o.sid), ev)

data = dict(streams=streams, states=STATE_NAMES, statuses=STATUS_NAMES)
OUT = Path(a.out)
OUT.mkdir(exist_ok=True)
WEB = Path(__file__).parent / 'dms01' / 'web'
(OUT / 'replay.html').write_text((WEB / 'replay_template.html').read_text().replace('/*DATA*/', json.dumps(data)))

# overview page: headline numbers straight from the evaluation tables
M = pd.read_csv(R / 'metrics_lodo.csv')
B = pd.read_csv(R / 'baselines.csv')
T = pd.read_csv(R / 'timing.csv')
d01 = M[M.scenario == 'D01_new_driver']
cols = ['auroc', 'recall', 'far', 'macro_f1', 'alarm_far', 'alarm_precision']
summary = dict(
    d01={s: dict(**{c: float(g[c].mean()) for c in cols}, worst=float(g.auroc.min())) for s, g in d01.groupby('system')},
    eye075={s: float(g.auroc.mean()) for s, g in M[M.scenario == 'D03_eye_size_0.75'].groupby('system')},
    baselines=[dict(name=n, auroc=float(g.auroc.mean()), worst=float(g.auroc.min()), recall=float(g.recall.mean()),
                    far=float(g.far.mean()), macro_f1=float(g.macro_f1.mean())) for n, g in B.groupby('system')],
    published_auroc='0.626', us_per_frame=int(round(T.sec_per_frame.mean() * 1e6)))
(OUT / 'index.html').write_text((WEB / 'index_template.html').read_text().replace('/*SUMMARY*/', json.dumps(summary)))
old = OUT / 'dms01_replay.html'
if old.exists():
    old.unlink()
print(f'wrote {OUT}/index.html and {OUT}/replay.html ({len(streams)} sessions, '
      f'{(OUT / "replay.html").stat().st_size/1e6:.1f} MB)')
