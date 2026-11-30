"""Test scenarios D01-D12 built only from held-out drivers."""
import numpy as np
import pandas as pd

from . import augment as A
from .data import concat_streams


def _streams(df):
    return {sid: g.reset_index(drop=True) for sid, g in df.groupby('sid', sort=False)}


def _cat(parts, sid):
    parts = [p for p in parts if p is not None and len(p)]
    return concat_streams(parts, sid) if parts else None


def _pick(S, *keys):
    return [S[k] for k in S if all(x in k for x in keys)]


def drowsy_segments(s):
    """Contiguous label==1 runs of a stream."""
    y = (s.label == 1).to_numpy()
    on = np.flatnonzero(np.diff(np.r_[0, y.astype(int)]) == 1)
    off = np.flatnonzero(np.diff(np.r_[y.astype(int), 0]) == -1)
    return [s.iloc[a:b + 1] for a, b in zip(on, off)]


def single_driver(df, rng):
    """Scenarios needing one held-out driver. Returns {code: stream table}."""
    S = _streams(df)
    sc = {}
    sc['D01_new_driver'] = df
    crops = [A.crop_start_drowsy(s) for s in S.values()]
    d02 = [c for c in crops if c is not None]
    drowsy_first = []
    for gl in ('_glasses_', '_noglasses_'):
        sl, ns = _pick(S, gl, 'sleepyCombination'), _pick(S, gl, 'nonsleepy')
        sl = [x for x in sl if 'nonsleepy' not in x.sid.iloc[0]]
        if sl and ns:
            seg = drowsy_segments(sl[0])
            if seg:
                drowsy_first.append(_cat([max(seg, key=len), ns[0]], f'{sl[0].sid.iloc[0]}_drowsyfirst'))
    sc['D02_start_drowsy'] = pd.concat(d02 + drowsy_first, ignore_index=True)
    drifted = [A.drift(s) for s in S.values()]
    gl_join = _cat(_pick(S, '_glasses_') + _pick(S, '_noglasses_'), 'glasses_join')
    sc['D03_gradual_drift'] = pd.concat(drifted + ([gl_join] if gl_join is not None else []), ignore_index=True)
    # atypical eye geometry: same behaviour with smaller / larger eyes than any training driver
    for k in (0.75, 1.3):
        sc[f'D03_eye_size_{k:g}'] = pd.concat([A.scale(s, k, suffix=f'_x{k:g}') for s in S.values()],
                                              ignore_index=True)
    segs = [seg for s in S.values() for seg in drowsy_segments(s)]
    ns = _pick(S, 'nonsleepy')
    sc['D04_long_drowsy'] = _cat(segs + ns[:1], 'long_drowsy')
    for sig in (0.01, 0.02, 0.04):
        sc[f'D07_noise_{sig:g}'] = pd.concat([A.noise(s, sig, rng) for s in S.values()], ignore_index=True)
    for f in (0.1, 0.3, 0.5):
        sc[f'D08_missing_{f:g}'] = pd.concat([A.drop(s, f, rng) for s in S.values()], ignore_index=True)
    sc['D10_combined'] = pd.concat([A.drop(A.noise(c, 0.02, rng), 0.3, rng) for c in d02], ignore_index=True)
    sc['D12_high_uncertainty'] = pd.concat([A.drop(A.noise(c, 0.04, rng), 0.5, rng) for c in d02], ignore_index=True)
    return sc


def driver_pair(dfa, dfb):
    """D05 (sudden switch A->B) and D06 (A -> B -> A), plus the no-B reference for forgetting."""
    SA, SB = _streams(dfa), _streams(dfb)
    a_all = list(SA.values())
    half = max(1, len(a_all) // 2)
    a1, a2 = a_all[:half], a_all[half:] or a_all[:1]
    b_all = list(SB.values())
    a, b = dfa.drv.iloc[0], dfb.drv.iloc[0]
    sc = {
        'D05_switch': _cat(a1 + b_all, f'{a}to{b}'),
        'D06_return': _cat(a1 + b_all + a2, f'{a}to{b}to{a}'),
        'D06_ref_noB': _cat(a1 + a2, f'{a}to{a}'),
    }
    seg_len = sum(len(x) for x in a2)
    return sc, seg_len
