"""End-to-end DMS-01 system: training (with inner out-of-fold stages) and inference."""
import pickle
import time
from dataclasses import replace

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .augment import training_augment
from .data import make_sessions
from .calibrator import CalParams, Prior, run_calibrator
from .features import calibrated_features, invariant_features, raw_features
from .models import Ensemble
from .quality import clean


MAIN_DROP = 'blinkrate'


def _with_cal(c, cal):
    return pd.concat([c, cal], axis=1)


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


class Platt:
    def fit(self, p, y):
        self.lr = LogisticRegression(C=1e3).fit(_logit(p)[:, None], y.astype(int))
        return self

    def predict(self, p):
        return self.lr.predict_proba(_logit(p)[:, None])[:, 1]


class DMSSystem:
    """Frozen static anchor + adaptive model on self-calibrated EAR features."""

    def __init__(self, k=5, cal_params=None, seed=0):
        self.k, self.seed = k, seed
        self.cal_params = cal_params or CalParams()
        self.static = self.main = self.prior = None
        self.cal_main = self.cal_static = None
        self.oof = None

    def _main_X(self, c, cal, Xr):
        X = pd.concat([Xr, calibrated_features(_with_cal(c, cal))], axis=1)
        # personalised blink rate: absolute blink counts are left out of the adaptive model, which sees blink rate only
        # relative to the driver's own normal (br_rel*). Webcam test: frequent but normal blinking raised the risk.
        return X.drop(columns=[k for k in X.columns if MAIN_DROP in k])

    # ------------------------------------------------------------------ training
    def fit(self, streams, verbose=True):
        t0 = time.time()
        rng = np.random.default_rng(self.seed)
        aug = training_augment([g for _, g in streams.groupby('sid', sort=False)], rng)
        kind = aug.sid.str.extract(r'(_crop|_augs|_aug)$')[0].fillna('_orig')
        aug['sess_key'] = aug.drv + aug.gl + kind
        c = clean(make_sessions(aug, rng, 'sess_key'))
        self.prior = Prior.fit(clean(streams))
        Xr = raw_features(c)
        y = c.label.to_numpy(float)
        drv, sid = c.drv.to_numpy(), c.sid.to_numpy()
        drivers = sorted(set(drv))

        def oof_and_full(X):
            p = np.full(len(c), np.nan)
            for d in drivers:
                m = drv == d
                p[m] = Ensemble(self.k).fit(X[~m], y[~m], sid[~m], seed=self.seed).predict(X[m])[0]
            return p, Ensemble(self.k).fit(X, y, sid, seed=self.seed)

        p_s, self.static = oof_and_full(Xr)
        if verbose:
            print(f'  static done {time.time()-t0:.0f}s')
        cal, _ = run_calibrator(c, p_s, self.prior, self.cal_params)
        p_m, self.main = oof_and_full(self._main_X(c, cal, Xr))
        if verbose:
            print(f'  adaptive done {time.time()-t0:.0f}s')
        ok = ~np.isnan(y)
        self.cal_static = Platt().fit(p_s[ok], y[ok])
        self.cal_main = Platt().fit(p_m[ok], y[ok])
        self.oof = pd.DataFrame(dict(sid=sid, drv=drv, label=y, q=c.q.to_numpy(), cal_w=cal.cal_w.to_numpy(),
                                     p_static=self.cal_static.predict(p_s), p=self.cal_main.predict(p_m)))
        return self

    # ----------------------------------------------------------------- inference
    def predict(self, streams, adapt=True):
        c = clean(streams)
        Xr = raw_features(c)
        p_s_raw, sd_s = self.static.predict(Xr)
        params = self.cal_params if adapt else replace(self.cal_params, adapt=False)
        cal, events = run_calibrator(c, p_s_raw, self.prior, params)
        p_m_raw, sd_m = self.main.predict(self._main_X(c, cal, Xr))
        cc = _with_cal(c, cal)
        keep = ['sid'] + (['session'] if 'session' in cc else []) + \
            ['drv', 't', 'ear', 'ear_c', 'valid', 'q', 'label', 'cal_b', 'cal_c', 'cal_w',
             'cal_status', 'cal_profile'] + [k for k in ('src', 'sc', 'gl') if k in cc]
        out = cc[keep].copy()
        out['p_static'], out['sd_static'] = self.cal_static.predict(p_s_raw), sd_s
        out['p_static_raw'] = p_s_raw
        out['p_main_raw'], out['sd_adapt'] = p_m_raw, sd_m
        out['p'] = self.cal_main.predict(p_m_raw)
        return out, events

    def save(self, path):
        with open(path, 'wb') as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, 'rb') as f:
            return pickle.load(f)
