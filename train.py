"""Train the deployable DMS-01 system on all four drivers and save it.

Usage: python3 train.py [--k 5] [--out models/dms01_system.pkl]
"""
import argparse
import time
from pathlib import Path

from dms01.data import load_streams
from dms01.decision import fit_decision
from dms01.pipeline import DMSSystem

ap = argparse.ArgumentParser()
ap.add_argument('--k', type=int, default=5)
ap.add_argument('--out', default='models/dms01_system.pkl')
a = ap.parse_args()
t0 = time.time()
sysm = DMSSystem(k=a.k).fit(load_streams())
oof = sysm.oof[~sysm.oof.sid.str.contains('_aug')]
sysm.decision = fit_decision(oof)
sysm.decision_static = fit_decision(oof.assign(p=oof.p_static, cal_w=1.0))
Path(a.out).parent.mkdir(exist_ok=True)
sysm.save(a.out)
print(f'saved {a.out} ({Path(a.out).stat().st_size/1e6:.2f} MB) in {time.time()-t0:.0f}s')
print('decision thresholds:', sysm.decision)
