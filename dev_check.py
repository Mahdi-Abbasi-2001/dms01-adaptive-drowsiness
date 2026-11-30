"""Quick development check: LODO AUROC of static vs adaptive on original and start-drowsy streams."""
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from dms01.augment import crop_start_drowsy
from dms01.data import load_streams
from dms01.pipeline import DMSSystem

K = int(sys.argv[1]) if len(sys.argv) > 1 else 1
from dms01.calibrator import CalParams
VAR = dict(a.split('=') for a in sys.argv[2:])
CP = CalParams(**{k: (type(getattr(CalParams(), k))(v) if not isinstance(getattr(CalParams(), k), bool) else v == '1') for k, v in VAR.items()})
print('params', VAR)
S = load_streams()
rows = []
for d in sorted(S.drv.unique()):
    t = time.time()
    tr, te = S[S.drv != d], S[S.drv == d]
    sysm = DMSSystem(k=K, cal_params=CP).fit(tr, verbose=False)
    crops = [crop_start_drowsy(g) for _, g in te.groupby('sid', sort=False)]
    crops = pd.concat([c for c in crops if c is not None], ignore_index=True)
    from dms01.data import make_sessions
    rng = np.random.default_rng(0)
    sets = [('orig', te), ('crop', crops)]
    for i in range(2):
        sets += [(f'sess{i}', make_sessions(te.assign(k=te.drv+te.gl), rng, 'k')), (f'sesscrop{i}', make_sessions(crops.assign(k=crops.drv+crops.gl), rng, 'k'))]
    for name, stream in sets:
        for adapt in (True, False):
            o, ev = sysm.predict(stream, adapt=adapt)
            m = o.label.notna()
            r = dict(drv=d, set=name, adapt=adapt, n_ev=len(ev))
            for k in ('p_static', 'p_adapt', 'p'):
                r[k] = roc_auc_score(o.label[m], o[k][m])
            rows.append(r)
    print(d, f'{time.time()-t:.0f}s', flush=True)
R = pd.DataFrame(rows)

print(R.assign(set=R.set.str.replace(r'\d$','',regex=True)).groupby(['set', 'adapt'])[['p_static', 'p_adapt', 'p']].agg(['mean', 'min']).round(3).to_string())
