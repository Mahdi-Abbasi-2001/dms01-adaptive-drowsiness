"""Run the full DMS-01 evaluation and write results/ (tables, events, predictions for the demo).

Usage: python3 run_eval.py [--k 5] [--pair-k 3] [--quick]
"""
import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

from dms01.data import load_streams
from dms01.evaluate import baselines, run_lodo, run_pairs

ap = argparse.ArgumentParser()
ap.add_argument('--k', type=int, default=5)
ap.add_argument('--pair-k', type=int, default=3)
ap.add_argument('--quick', action='store_true', help='k=1 everywhere, skip pair scenarios')
ap.add_argument('--out', default='results')
ap.add_argument('--seed', type=int, default=0)
a = ap.parse_args()
if a.quick:
    a.k = a.pair_k = 1
OUT = Path(a.out)
OUT.mkdir(exist_ok=True)
t0 = time.time()
S = load_streams()

print('LODO folds + scenarios D01-D04, D07, D08, D10-D12')
M, U, E, P, T = run_lodo(S, k=a.k, seed=a.seed)
M.to_csv(OUT / 'metrics_lodo.csv', index=False)
U.to_csv(OUT / 'unsafe_adaptation.csv', index=False)
E.to_csv(OUT / 'calibration_events.csv', index=False)
T.to_csv(OUT / 'timing.csv', index=False)
with open(OUT / 'preds_lodo.pkl', 'wb') as f:
    pickle.dump(P, f)

from dms01.evaluate import measure_adaptation_time
json.dump(measure_adaptation_time(S), open(OUT / 'adaptation_time.json', 'w'))

B = baselines(S)
B.to_csv(OUT / 'baselines.csv', index=False)

if not a.quick:
    print('Leave-two-drivers-out: D05 switch, D06 return, D09 limited training')
    MP, PP = run_pairs(S, k=a.pair_k, seed=a.seed)
    MP.to_csv(OUT / 'metrics_pairs.csv', index=False)
    with open(OUT / 'preds_pairs.pkl', 'wb') as f:
        pickle.dump(PP, f)

print(f'done in {(time.time()-t0)/60:.1f} min')
json.dump(dict(k=a.k, pair_k=a.pair_k, minutes=(time.time() - t0) / 60), open(OUT / 'run_info.json', 'w'))
