"""Choose the self-calibration speed: invariant features with different level windows."""
import sys, time
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from dms01 import augment as A
from dms01.augment import training_augment
from dms01.data import load_streams, make_sessions
from dms01.features import invariant_features, raw_features
from dms01.models import Ensemble
from dms01.quality import clean
WINS = {'w30s': 900, 'w2m': 3600, 'sess': None}
S = load_streams(); rows = []
for d in sorted(S.drv.unique()):
    t0 = time.time(); rng = np.random.default_rng(0)
    tr = S[S.drv != d]
    aug = training_augment([g for _, g in tr.groupby('sid', sort=False)], rng)
    kind = aug.sid.str.extract(r'(_crop|_aug)$')[0].fillna('_orig')
    c = clean(make_sessions(aug.assign(k=aug.drv + aug.gl + kind), rng, 'k'))
    y, sid = c.label.to_numpy(float), c.sid.to_numpy()
    Xr = raw_features(c)
    M = {'static': Ensemble(1).fit(Xr, y, sid)}
    for k, w in WINS.items():
        M[k] = Ensemble(1).fit(pd.concat([Xr, invariant_features(c, w).drop(columns=['qf_q', 'qf_gap'])], axis=1), y, sid)
    te = S[S.drv == d]; G = [g for _, g in te.groupby('sid', sort=False)]
    crops = [x for x in (A.crop_start_drowsy(g) for g in G) if x is not None]
    ns = [g for g in G if 'nonsleepy' in g.sid.iloc[0]]
    sets = {'orig': te, 'D02': pd.concat(crops + ns, ignore_index=True)}
    for k in (0.75, 1.3):
        sets[f'scale{k}'] = pd.concat([A.scale(g, k) for g in G], ignore_index=True)
    sets['drift0.75'] = pd.concat([A.drift(g, 0.75, 1800) for g in G], ignore_index=True)
    r2 = np.random.default_rng(1)
    for name, st in sets.items():
        for rep in range(2):
            ct = clean(make_sessions(st.assign(k=st.drv + st.gl), r2, 'k'))
            mm = ct.label.notna().to_numpy(); Xrt = raw_features(ct)
            r = dict(drv=d, set=name, rep=rep, static=roc_auc_score(ct.label[mm], M['static'].predict(Xrt)[0][mm]))
            for k, w in WINS.items():
                r[k] = roc_auc_score(ct.label[mm], M[k].predict(pd.concat([Xrt, invariant_features(ct, w).drop(columns=['qf_q', 'qf_gap'])], axis=1))[0][mm])
            rows.append(r)
    print(d, f'{time.time()-t0:.0f}s', flush=True)
R = pd.DataFrame(rows); R.to_csv('results/dev_win.csv', index=False)
cols = ['static'] + list(WINS)
print(R.groupby('set')[cols].mean().round(3)); print(R.groupby('set')[cols].min().round(3))
