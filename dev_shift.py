"""Adaptive system vs static anchor vs adaptation-off, in-distribution and under shifts."""
import time
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from dms01 import augment as A
from dms01.data import load_streams, make_sessions
from dms01.pipeline import DMSSystem
import sys
from dms01.calibrator import CalParams
_d = CalParams()
CP = CalParams(**{k: (v == '1' if isinstance(getattr(_d, k), bool) else type(getattr(_d, k))(v)) for k, v in (a.split('=') for a in sys.argv[1:])})
print('params', sys.argv[1:])
S = load_streams(); rows = []; EV = []
for d in sorted(S.drv.unique()):
    t = time.time()
    m = DMSSystem(k=1, cal_params=CP).fit(S[S.drv != d], verbose=False)
    te = S[S.drv == d]; G = [g for _, g in te.groupby('sid', sort=False)]
    crops = [x for x in (A.crop_start_drowsy(g) for g in G) if x is not None]
    ns = [g for g in G if 'nonsleepy' in g.sid.iloc[0]]
    sets = {'orig': te, 'D02': pd.concat(crops + ns, ignore_index=True)}
    for k in (0.75, 1.3):
        sets[f'scale{k}'] = pd.concat([A.scale(g, k) for g in G], ignore_index=True)
    sets['drift0.75'] = pd.concat([A.drift(g, 0.75, 1800) for g in G], ignore_index=True)
    rng = np.random.default_rng(1)
    for name, st in sets.items():
        st = make_sessions(st.assign(k=st.drv + st.gl), rng, 'k')
        r = dict(drv=d, set=name)
        for adapt in (True, False):
            o, ev = m.predict(st, adapt=adapt)
            mm = o.label.notna()
            r['adapt' if adapt else 'off'] = roc_auc_score(o.label[mm], o.p[mm])
            if adapt:
                r['static'] = roc_auc_score(o.label[mm], o.p_static[mm]); r['n_ev'] = len(ev)
                EV += [dict(e, drv=d, set=name) for e in ev]
        rows.append(r)
    print(d, f'{time.time()-t:.0f}s', flush=True)
R = pd.DataFrame(rows)
print(R.groupby('set')[['static', 'off', 'adapt', 'n_ev']].mean().round(3))
print(R.groupby('set')[['static', 'off', 'adapt']].min().round(3))
print(pd.DataFrame(EV).groupby(['set', 'kind']).size() if EV else 'no events')
