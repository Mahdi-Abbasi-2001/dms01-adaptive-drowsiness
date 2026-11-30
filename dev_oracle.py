"""Upper bound of output-level (per-driver threshold / score-shift) adaptation."""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from dms01.data import load_streams
from dms01.pipeline import DMSSystem

S = load_streams()
outs = []
for d in sorted(S.drv.unique()):
    m = DMSSystem(k=1).fit(S[S.drv != d], verbose=False)
    o, _ = m.predict(S[S.drv == d], adapt=False)
    oof = m.oof[~m.oof.sid.str.contains('_crop|_aug')]
    yo = oof.label.notna()
    grid = np.linspace(0.05, 0.95, 37)
    f = [f1_score(oof.label[yo], oof.p_adapt[yo] >= t, average='macro') for t in grid]
    o['thr_global'] = grid[int(np.argmax(f))]
    outs.append(o)
    print(d, flush=True)
O = pd.concat(outs)
O.to_pickle('results/dev_oracle_preds.pkl')
O = O[O.label.notna()]
print('pooled AUROC adapt', roc_auc_score(O.label, O.p_adapt), 'static', roc_auc_score(O.label, O.p_static))
for d, g in O.groupby('drv'):
    y, p, t = g.label, g.p_adapt, g.thr_global.iloc[0]
    fg = f1_score(y, p >= t, average='macro')
    fo = max(f1_score(y, p >= x, average='macro') for x in np.linspace(0.02, 0.98, 49))
    print(d, 'thrG %.2f' % t, 'mF1 global %.3f oracle-thr %.3f' % (fg, fo),
          'recall %.2f FAR %.2f' % ((p[y == 1] >= t).mean(), (p[y == 0] >= t).mean()),
          'mean p alert %.2f drowsy %.2f' % (p[y == 0].mean(), p[y == 1].mean()))
