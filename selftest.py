"""Self-tests for the DMS-01 system (plain asserts; run: python3 selftest.py).

1. Causality / streaming equivalence: outputs at time t do not change when frames after t
   are altered or removed (so batch evaluation equals frame-by-frame streaming).
2. Uncertainty never suppresses an alarm.
3. Calibrator stays within physical bounds and is exactly the prior when adaptation is off.
4. No forbidden fields (label, driver id, scenario, file name, frame position) reach a model.
5. CPU inference time per frame.
"""
import time

import numpy as np

from dms01.calibrator import Prior
from dms01.data import load_streams, make_sessions
from dms01.decision import ALARM, decide, fit_decision
from dms01.pipeline import DMSSystem

S = load_streams()
test_drv = '006'
print('training a small system (k=1) on drivers != 006 ...')
sysm = DMSSystem(k=1).fit(S[S.drv != test_drv], verbose=False)
dp = fit_decision(sysm.oof[~sysm.oof.sid.str.contains('_aug')])
te = make_sessions(S[S.drv == test_drv].assign(k='sess'), np.random.default_rng(0), 'k').drop(columns='k')

# 1. causality: change everything after t0, outputs before t0 must be identical
full, _ = sysm.predict(te)
full = decide(full, dp)
t0 = len(te) // 2
alt = te.copy()
alt.loc[alt.index[t0:], 'ear'] = np.random.default_rng(1).uniform(0.05, 0.5, len(te) - t0)
pre, _ = sysm.predict(alt)
pre = decide(pre, dp)
for col in ('p', 'p_static', 'cal_b', 'cal_c', 'uncertainty', 'state'):
    a, b = full[col].to_numpy()[:t0], pre[col].to_numpy()[:t0]
    assert np.allclose(a, b, equal_nan=True), f'future leakage in {col}'
trunc, _ = sysm.predict(te.iloc[:t0])
assert np.allclose(trunc.p.to_numpy(), full.p.to_numpy()[:t0]), 'prefix run differs from full run'
print('[ok] causality: outputs before t are independent of frames after t (streaming == batch)')

# 2. never suppress: alarms identical when uncertainty is forced to its maximum
assert ((full.alarm == 1) <= (full.state == ALARM)).all()
worst = full.drop(columns=['state', 'alarm', 'warn']).assign(q=0.0, sd_adapt=1.0, sd_static=1.0)
worst = decide(worst, dp)
assert (worst.alarm.to_numpy() == full.alarm.to_numpy()).all(), 'uncertainty changed an alarm'
assert (worst.state[full.alarm == 1] == ALARM).all()
print(f'[ok] never-suppress: {int(full.alarm.sum())} alarm frames unchanged under maximal uncertainty')

# 3. calibrator bounds and adaptation-off behaviour
assert full.cal_b.between(0.0, 0.6).all() and full.cal_c.between(0.0, 0.6).all()
assert (full.cal_c <= full.cal_b).all()
off, _ = sysm.predict(te, adapt=False)
assert np.allclose(off.cal_b, sysm.prior.mu_b) and (off.cal_w == 0).all()
print(f'[ok] calibrator bounds; adaptation-off == population prior (b={sysm.prior.mu_b:.3f})')

# 4. forbidden inputs
forbidden = ('label', 'drv', 'driver', 'sc', 'scenario', 'sid', 'image', 'fr', 't', 'frame', 'gl', 'src')
for name, ens in (('static', sysm.static), ('adaptive', sysm.main)):
    bad = [c for c in ens.cols if c in forbidden]
    assert not bad, f'{name} uses forbidden columns {bad}'
print(f'[ok] no forbidden inputs (static {len(sysm.static.cols)} features, adaptive {len(sysm.main.cols)} features)')

# 5. timing
t = time.perf_counter()
sysm.predict(te)
dt = (time.perf_counter() - t) / len(te)
print(f'[ok] CPU inference {dt*1e6:.0f} us/frame (budget at 30 fps: 33333 us)')
print('all self-tests passed')
