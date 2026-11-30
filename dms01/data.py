"""Loading, parsing and stream construction for the DMS-01 eye-feature data.

A *stream* is a contiguous per-frame series identified by ``sid``. Missing frames
(gaps in the frame index) are reinserted as rows with ``ear = NaN`` and
``label = NaN`` so that every stream has a uniform 30 fps time base.

Columns of a stream table:
    sid    stream id (str)
    drv    driver id   -- evaluation / splitting only, never a model input
    gl     glasses flag -- evaluation only
    sc     scenario     -- evaluation only (it leaks the label)
    t      frame index within the stream, 0..n-1 (time base only)
    ear    eye aspect ratio (NaN = missing)
    label  1 drowsy, 0 alert, NaN for reinserted frames
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / 'data' / 'dms01' / 'eye_features.csv'
FPS = 30
META_COLS = ['sid', 'drv', 'gl', 'sc', 't', 'label']


def load_raw(path=CSV):
    d = pd.read_csv(path)
    p = d.image_name.str.replace('.jpg', '', regex=False).str.split('_', expand=True)
    d['drv'], d['gl'], d['sc'] = p[0], p[1], p[2]
    d['fr'] = p[3].astype(int)
    d['sid'] = d.drv + '_' + d.gl + '_' + d.sc
    return d.drop(columns=['image_name']).sort_values(['sid', 'fr']).reset_index(drop=True)


def to_streams(d):
    """Reindex each sequence to a contiguous frame range (gaps -> NaN rows)."""
    out = []
    for sid, g in d.groupby('sid', sort=True):
        full = pd.RangeIndex(g.fr.min(), g.fr.max() + 1)
        s = g.set_index('fr').reindex(full)
        s['sid'], s['drv'], s['gl'], s['sc'] = sid, g.drv.iloc[0], g.gl.iloc[0], g.sc.iloc[0]
        s['t'] = np.arange(len(s))
        out.append(s.reset_index(drop=True)[['sid', 'drv', 'gl', 'sc', 't', 'ear', 'label']])
    return pd.concat(out, ignore_index=True)


def load_streams():
    return to_streams(load_raw())


def concat_streams(parts, sid):
    """Join several stream tables end to end into one new stream ``sid``.

    Original driver/scenario columns are kept per row (for evaluation)."""
    s = pd.concat(parts, ignore_index=True)
    s['src'] = s['sid']
    s['sid'] = sid
    s['t'] = np.arange(len(s))
    return s


def stream_list(df):
    return [g.reset_index(drop=True) for _, g in df.groupby('sid', sort=False)]


def drivers(df):
    return sorted(df.drv.unique())


def make_sessions(df, rng, key='drv'):
    """Order streams into continuous calibration sessions.

    Streams sharing ``df[key]`` form one session (one vehicle / driver run). Their
    order inside the session is random, so a session does not systematically
    start alert. Calibration state carries across streams of a session; features
    stay per stream."""
    parts = []
    for k, g in df.groupby(key, sort=False):
        sids = list(dict.fromkeys(g.sid))
        rng.shuffle(sids)
        for s in sids:
            x = g[g.sid == s].copy()
            x['session'] = str(k)
            parts.append(x)
    return pd.concat(parts, ignore_index=True)
