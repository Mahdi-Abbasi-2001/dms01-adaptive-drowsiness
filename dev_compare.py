"""Head-to-head: static (raw) vs raw+invariant vs full adaptive (raw+invariant+session calibration).

All three are trained and tested consistently (no train/test mismatch); LODO over 4 drivers."""
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from dms01 import augment as A
from dms01.augment import training_augment
from dms01.calibrator import CalParams, Prior, run_calibrator
from dms01.data import load_streams, make_sessions
from dms01.features import calibrated_features, invariant_features, raw_features
from dms01.models import Ensemble
from dms01.quality import clean


def feats(c, cal=None):
    Xr, Xi = raw_features(c), invariant_features(c).drop(columns=['qf_q', 'qf_gap'])
    out = {'static': Xr, 'inv': pd.concat([Xr, Xi], axis=1)}
    if cal is not None:
        cc = pd.concat([c, cal], axis=1)
        out['adaptive'] = pd.concat([Xr, Xi, calibrated_features(cc)], axis=1)
    return out


S = load_streams()
rows = []
for d in sorted(S.drv.unique()):
    t0 = time.time()
    rng = np.random.default_rng(0)
    tr = S[S.drv != d]
    aug = training_augment([g for _, g in tr.groupby('sid', sort=False)], rng)
    kind = aug.sid.str.extract(r'(_crop|_aug)$')[0].fillna('_orig')
    c = clean(make_sessions(aug.assign(k=aug.drv + aug.gl + kind), rng, 'k'))
    prior = Prior.fit(clean(tr))
    y, sid, drv = c.label.to_numpy(float), c.sid.to_numpy(), c.drv.to_numpy()
    F = feats(c)
    # gate = invariant model OOF (eye-size invariant), learned threshold
    Xg = F['inv']
    pg = np.full(len(c), np.nan)
    for dd in sorted(set(drv)):
        m = drv == dd
        pg[m] = Ensemble(1).fit(Xg[~m], y[~m], sid[~m]).predict(Xg[m])[0]
    gate_model = Ensemble(1).fit(Xg, y, sid)
    ok = ~np.isnan(y)
    CP = CalParams(gate_p=float(np.quantile(pg[ok & (y == 1)], 0.3)))
    cal, _ = run_calibrator(c, pg, prior, CP)
    F = feats(c, cal)
    models = {k: Ensemble(1).fit(X, y, sid) for k, X in F.items()}

    te = S[S.drv == d]
    G = [g for _, g in te.groupby('sid', sort=False)]
    sets = {'orig': te, 'crop': pd.concat([x for x in (A.crop_start_drowsy(g) for g in G) if x is not None])}
    for k in (0.7, 0.8, 1.25, 1.4):
        sets[f'scale{k}'] = pd.concat([A.scale(g, k) for g in G], ignore_index=True)
    sets['drift0.75'] = pd.concat([A.drift(g, 0.75, 1800) for g in G], ignore_index=True)
    r2 = np.random.default_rng(1)
    for name, st in sets.items():
        st = make_sessions(st.assign(k=st.drv + st.gl), r2, 'k')
        ct = clean(st)
        pgt = gate_model.predict(feats(ct)['inv'])[0]
        calt, ev = run_calibrator(ct, pgt, prior, CP)
        Ft = feats(ct, calt)
        mm = ct.label.notna().to_numpy()
        r = dict(drv=d, set=name, n_ev=len(ev), b_err=float(np.median(np.abs(calt.cal_b - ct.ear_c[ct.valid == 1].quantile(.9)))))
        for k, mdl in models.items():
            r[k] = roc_auc_score(ct.label[mm], mdl.predict(Ft[k])[0][mm])
        rows.append(r)
    print(d, f'{time.time()-t0:.0f}s', flush=True)
R = pd.DataFrame(rows)
R.to_csv('results/dev_compare.csv', index=False)
print(R.groupby('set')[['static', 'inv', 'adaptive', 'b_err']].mean().round(3))
print(R.groupby('set')[['static', 'inv', 'adaptive']].min().round(3))
