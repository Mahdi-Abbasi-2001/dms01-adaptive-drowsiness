"""Full evaluation: LODO folds, scenario suite D01-D12, driver-pair scenarios, metrics."""
import time

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from . import scenarios as SC
from .data import make_sessions
from .decision import ALARM, UNCERTAIN, UNCERTAIN_ALERT, decide, fit_decision
from .pipeline import DMSSystem

SINGLE_SESSION_TAGS = ('glasses_join', 'long_drowsy', 'drowsyfirst')


def sessionize(st, rng):
    """Streams of the same driver + glasses condition form one session, in random order;
    purpose-built concatenated scenario streams are their own session."""
    k = st.drv.astype(str) + '_' + st.gl.astype(str)
    own = st.sid.str.contains('|'.join(SINGLE_SESSION_TAGS))
    st = st.assign(k=np.where(own, st.sid, k))
    return make_sessions(st, rng, 'k').drop(columns='k')


def frame_metrics(y, p, warn):
    y = np.asarray(y).astype(int)
    warn = np.asarray(warn).astype(int)
    pos, neg = y == 1, y == 0
    rec = warn[pos].mean() if pos.any() else np.nan
    far = warn[neg].mean() if neg.any() else np.nan
    prec = y[warn == 1].mean() if warn.any() else np.nan
    return dict(n=len(y), auroc=roc_auc_score(y, p) if pos.any() and neg.any() else np.nan,
                recall=rec, far=far, precision=prec, miss=1 - rec if pos.any() else np.nan,
                macro_f1=f1_score(y, warn, average='macro') if pos.any() and neg.any() else np.nan,
                brier=float(np.mean((np.asarray(p) - y) ** 2)))


def systems(sysm, dp_a, dp_s, st):
    """Run the adaptive system, the same system with adaptation off (D11) and the
    static anchor system. Returns {name: decided output}, adaptive events, seconds/frame."""
    t0 = time.perf_counter()
    o_a, ev = sysm.predict(st, adapt=True)
    dt = (time.perf_counter() - t0) / len(st)
    o_off, _ = sysm.predict(st, adapt=False)
    o_s = o_a.copy()
    o_s['p'], o_s['sd_adapt'] = o_s.p_static, o_s.sd_static
    # the warm-up rule belongs to the adaptive calibrator; static and adaptation-off have no warm-up
    o_s['cal_w'] = 1.0
    o_off = o_off.assign(cal_w=1.0)
    return {'adaptive': decide(o_a, dp_a), 'adapt_off': decide(o_off, dp_a),
            'static': decide(o_s, dp_s)}, ev, dt


def score_rows(outs, base):
    rows = []
    for name, o in outs.items():
        m = o.label.notna().to_numpy()
        # official Warning Status = level-1 warning (CHECK DRIVER or ALARM); level 2 = eye-confirmed ALARM
        # the system's drowsiness probability is the filtered one (p_smooth)
        r = dict(base, system=name, **frame_metrics(o.label[m], o.p_smooth[m], o.warn[m]))
        r.update({f'alarm_{k}': v for k, v in frame_metrics(o.label[m], o.p_smooth[m], o.alarm[m]).items()
                  if k in ('recall', 'far', 'macro_f1', 'precision')})
        st = o.state.to_numpy()
        r['uncertain_frac'] = float(np.isin(st, (UNCERTAIN, UNCERTAIN_ALERT)).mean())
        r['suppressed_alarms'] = int(((o.alarm == 1) & (o.state != ALARM)).sum())
        rows.append(r)
    return rows


def unsafe_adaptation(o):
    """Recall in the first vs last third of a long continuous drowsy exposure."""
    d = o[o.label == 1]
    n = len(d)
    if n < 300:
        return np.nan, np.nan
    first, last = d.warn.iloc[:n // 3].mean(), d.warn.iloc[-n // 3:].mean()
    return first, last


def fit_fold(train, k, seed=0, cal_params=None):
    sysm = DMSSystem(k=k, seed=seed, cal_params=cal_params).fit(train, verbose=False)
    oof = sysm.oof[~sysm.oof.sid.str.contains('_aug')]
    dp_a = fit_decision(oof)
    dp_s = fit_decision(oof.assign(p=oof.p_static, cal_w=1.0))
    return sysm, dp_a, dp_s


def run_lodo(S, k=5, seed=0, keep_preds=('D01_new_driver', 'D02_start_drowsy', 'D04_long_drowsy',
                                           'D03_gradual_drift'), log=print):
    rows, unsafe, events, preds, timing = [], [], [], {}, []
    for d in sorted(S.drv.unique()):
        t0 = time.time()
        sysm, dp_a, dp_s = fit_fold(S[S.drv != d], k, seed)
        rng = np.random.default_rng(seed + 7)
        scen = SC.single_driver(S[S.drv == d].reset_index(drop=True), rng)
        for code, st in scen.items():
            st = sessionize(st, rng)
            outs, ev, dt = systems(sysm, dp_a, dp_s, st)
            timing.append(dict(drv=d, scenario=code, sec_per_frame=dt, frames=len(st)))
            rows += score_rows(outs, dict(fold=d, drv=d, scenario=code))
            events += [dict(e, drv=d, scenario=code) for e in ev]
            if code.startswith('D04'):
                for name, o in outs.items():
                    f, l = unsafe_adaptation(o)
                    unsafe.append(dict(drv=d, system=name, recall_first=f, recall_last=l))
            if code in keep_preds:
                preds[(d, code)] = outs['adaptive'].assign(p_static_sys=outs['static'].p,
                                                           state_static=outs['static'].state,
                                                           alarm_static=outs['static'].alarm)
        log(f'  fold {d}: {time.time()-t0:.0f}s')
    return pd.DataFrame(rows), pd.DataFrame(unsafe), pd.DataFrame(events), preds, pd.DataFrame(timing)


def run_pairs(S, k=3, seed=0, log=print):
    """Leave-two-drivers-out: D05 switch, D06 return (+ forgetting), D09 limited training."""
    rows, preds = [], {}
    drivers = sorted(S.drv.unique())
    for i, a in enumerate(drivers):
        for b in drivers[i + 1:]:
            t0 = time.time()
            sysm, dp_a, dp_s = fit_fold(S[~S.drv.isin([a, b])], k, seed)
            rng = np.random.default_rng(seed + 11)
            # D09: only two training drivers, evaluated on both held-out drivers
            for d in (a, b):
                st = sessionize(S[S.drv == d].reset_index(drop=True), rng)
                outs, _, _ = systems(sysm, dp_a, dp_s, st)
                rows += score_rows(outs, dict(fold=f'{a}+{b}', drv=d, scenario='D09_two_train_drivers'))
            for x, y in ((a, b), (b, a)):
                for gl in ('glasses', 'noglasses'):
                    A_ = S[(S.drv == x) & (S.gl == gl)].reset_index(drop=True)
                    B_ = S[(S.drv == y) & (S.gl == gl)].reset_index(drop=True)
                    if A_.sid.nunique() < 2 or B_.empty:
                        continue
                    sc, ret_len = SC.driver_pair(A_, B_)
                    for code, st in sc.items():
                        outs, ev, _ = systems(sysm, dp_a, dp_s, st)
                        n = len(st)
                        if code == 'D05_switch':
                            part = {kk: o[o.drv == y] for kk, o in outs.items()}
                        else:   # A's return segment (last ret_len frames)
                            part = {kk: o.iloc[n - ret_len:] for kk, o in outs.items()}
                        base = dict(fold=f'{a}+{b}', drv=f'{x}->{y}', scenario=code, gl=gl,
                                    n_switch=sum(e['kind'] == 'switch' for e in ev),
                                    n_restore=sum(e['kind'] == 'restore' for e in ev))
                        rows += score_rows(part, base)
                        if code == 'D06_return' and not preds.get('pair'):
                            preds['pair'] = (f'{x}->{y}->{x} ({gl})', outs['adaptive'], ev)
            log(f'  pair {a}+{b}: {time.time()-t0:.0f}s')
    return pd.DataFrame(rows), preds


def baselines(S):
    """Fixed-threshold EAR and PERCLOS baselines with thresholds tuned on training drivers."""
    from .quality import clean
    rows = []
    c = clean(S)
    c['perclos30'] = c.groupby('sid').ear_c.transform(lambda s: (s < 0.21).astype(float).rolling(900, min_periods=1).mean())
    c['neg_ear'] = -c.ear_c
    for d in sorted(c.drv.unique()):
        tr, te = c[(c.drv != d) & c.label.notna()], c[(c.drv == d) & c.label.notna()]
        for name, col in (('EAR threshold', 'neg_ear'), ('PERCLOS 30 s', 'perclos30')):
            grid = np.quantile(tr[col], np.linspace(0.05, 0.95, 37))
            f = [f1_score(tr.label, tr[col] >= g, average='macro') for g in grid]
            thr = grid[int(np.argmax(f))]
            rows.append(dict(drv=d, system=name, scenario='D01_new_driver',
                             **frame_metrics(te.label, te[col], te[col] >= thr)))
    return pd.DataFrame(rows)


def measure_adaptation_time(S, prior=None, repeats=3):
    """Booklet metric 14: processing time of the online model update (the self-calibration
    step), in microseconds per frame, measured on real driver sessions."""
    import time as _time
    from .calibrator import CalParams, CalibratorState, Prior
    from .quality import clean
    c = clean(S)
    prior = prior or Prior.fit(c)
    x, v, q = c.ear_c.to_numpy(), c.valid.to_numpy(), c.q.to_numpy()
    pa = np.zeros(len(c))
    best = np.inf
    for _ in range(repeats):
        st = CalibratorState(prior, CalParams())
        t0 = _time.perf_counter()
        st.run(x, v, q, pa)
        best = min(best, (_time.perf_counter() - t0) / len(c))
    return dict(adaptation_us_per_frame=best * 1e6, frames=len(c))
