"""Uncertainty, conformal sets and the warning state machine.

States: 0 OK, 1 UNCERTAIN (low risk but insufficient information),
        2 UNCERTAIN_ALERT (soft warning: ambiguous and elevated risk), 3 ALARM.
The ALARM decision is computed before and independently of uncertainty, so an
uncertain state can never suppress an alarm; uncertainty can only escalate OK.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

OK, UNCERTAIN, UNCERTAIN_ALERT, ALARM = 0, 1, 2, 3
STATE_NAMES = {OK: 'OK', UNCERTAIN: 'UNCERTAIN', UNCERTAIN_ALERT: 'CHECK DRIVER (level 1)', ALARM: 'ALARM (level 2)'}


def ema(p, sid, alpha):
    out = np.empty(len(p))
    prev_sid, m = None, 0.0
    for i, (x, s) in enumerate(zip(p, sid)):
        if s != prev_sid:
            m, prev_sid = x, s
        m = alpha * x + (1 - alpha) * m
        out[i] = m
    return out


def state_filter(p, sid, prior, stay0, stay1, kappa):
    """Causal two-state (alert / drowsy) Bayesian filter over the per-frame probability.

    Drowsiness is a slowly changing state: each frame's probability is treated as
    tempered evidence (``kappa`` < 1 because neighbouring frames share their feature
    windows) and combined with the belief carried over from the previous frame
    through a sticky transition (``stay0`` / ``stay1`` = probability of remaining
    alert / drowsy from one frame to the next)."""
    p = np.clip(np.asarray(p, float), 1e-3, 1 - 1e-3)
    prior_odds = prior / (1 - prior)
    out = np.empty(len(p))
    prev_sid, post = None, prior
    for i in range(len(p)):
        if sid[i] != prev_sid:
            prev_sid, post = sid[i], prior
        pri = post * stay1 + (1 - post) * (1 - stay0)
        lr = ((p[i] / (1 - p[i])) / prior_odds) ** kappa
        post = pri * lr / (pri * lr + (1 - pri))
        out[i] = post
    return out


def _segment_frames(y, sid, label):
    """Mean length (frames) of contiguous runs of ``label`` within streams."""
    lens, run, prev = [], 0, None
    for v, s in zip(y, sid):
        if s != prev or v != label:
            if run:
                lens.append(run)
            run, prev = 0, s
        if v == label:
            run += 1
    if run:
        lens.append(run)
    return float(np.mean(lens)) if lens else 900.0


@dataclass
class DecisionParams:
    alpha: float = 1 / 15          # EMA smoothing (~0.5 s)
    tau_on: float = 0.5
    hyst: float = 0.05              # warnings switch off soon after the risk falls
    min_dur: int = 15               # frames above tau_on before ALARM (0.5 s)
    tau_safe: float = 0.9           # static-anchor safety floor
    q_lo: float = 0.0               # conformal thresholds (fitted)
    q_hi: float = 1.0
    min_quality: float = 0.6
    warm_k: float = 0.0             # extra alarm threshold while calibration confidence w is low
    # eye-evidence gate (domain rules relative to the driver's own calibrated open-eye level; not tuned)
    eye_gate: bool = True
    ev_open: float = 0.80           # 2 s median opening <= 80% of the driver's open level (relaxed gaze sits at ~85-92%)
    ev_closed_rel: float = 0.70     # a frame counts as 'closed' below 70% of the open level
    ev_closed_frac: float = 0.10    # >= 10% closed frames in the last 3 s
    ev_hold: int = 60               # evidence persists 2 s (blinks do not flicker the alarm)
    micro_rel: float = 0.55         # microsleep: continuously below 55% of the open level ...
    micro_frames: int = 45          # ... for >= 1.5 s raises an ALARM on its own
    narrow_rel: float = 0.65        # sustained narrowing: 2 s median opening <= 65% of the open level ...
    narrow_frames: int = 150        # ... for >= 5 s raises an ALARM on its own (PERCLOS-style)
    # drowsiness state filter (fitted on training drivers) and operating point
    use_filter: bool = False        # tested: did not reduce false alarms at equal recall, worse Brier
    f_prior: float = 0.5
    f_stay0: float = 0.999
    f_stay1: float = 0.999
    f_kappa: float = 0.1
    min_recall: float = 0.92        # operating point: fewest false alarms with recall >= this (training drivers)


def smooth(p, sid, P):
    if P.use_filter:
        return state_filter(p, sid, P.f_prior, P.f_stay0, P.f_stay1, P.f_kappa)
    return ema(p, sid, P.alpha)


def fit_decision(oof, far_safe=0.05, alpha_conf=0.1, use_filter=False):
    """Choose thresholds on inner out-of-fold predictions (training drivers only)."""
    P = DecisionParams(use_filter=use_filter)
    m = oof.label.notna().to_numpy()
    y = oof.label.to_numpy()[m].astype(int)
    sid = oof.sid.to_numpy()
    if use_filter:
        yl, sl = oof.label.to_numpy()[m], sid[m]
        # how long alert / drowsy states last; capped at 30 s so the filter stays responsive
        d0 = min(_segment_frames(yl, sl, 0), 900.0)
        d1 = min(_segment_frames(yl, sl, 1), 900.0)
        P.f_stay0, P.f_stay1 = 1 - 1 / d0, 1 - 1 / d1
        P.f_prior = float(np.clip(y.mean(), 0.05, 0.95))
        best = None
        for kap in (1 / 60, 1 / 30, 1 / 15, 1 / 8, 1 / 4):     # evidence weight: best probability calibration
            q = state_filter(oof.p.to_numpy(), sid, P.f_prior, P.f_stay0, P.f_stay1, kap)[m]
            brier = float(np.mean((q - y) ** 2))
            if best is None or brier < best[0]:
                best = (brier, kap)
        P.f_kappa = best[1]
    ps = smooth(oof.p.to_numpy(), sid, P)[m]
    # operating point: the fewest false alarms that still detects >= min_recall of drowsy frames
    grid = np.linspace(0.1, 0.9, 81)
    ok = [(t, (ps[y == 0] >= t).mean()) for t in grid if (ps[y == 1] >= t).mean() >= P.min_recall]
    if ok:
        P.tau_on = float(min(ok, key=lambda z: z[1])[0])
    else:
        f1 = [f1_score(y, (ps >= t).astype(int), average='macro') for t in grid]
        P.tau_on = float(grid[int(np.argmax(f1))])
    # warm-up: require stronger evidence for an ALARM while the driver is not yet calibrated
    if 'cal_w' in oof:
        w = oof.cal_w.to_numpy()[m]
        ks = np.linspace(0, 0.6, 13)
        f1k = [f1_score(y, (ps >= P.tau_on + k * (1 - w)).astype(int), average='macro') for k in ks]
        P.warm_k = float(ks[int(np.argmax(f1k))])
    st = oof.p_static.to_numpy()[m]
    P.tau_safe = float(max(np.quantile(st[y == 0], 1 - far_safe), P.tau_on))
    # Mondrian (class-conditional) split conformal on the calibrated probability
    p = oof.p.to_numpy()[m]
    P.q_hi = float(np.quantile(1 - p[y == 1], 1 - alpha_conf))   # drowsy kept if 1-p <= q_hi
    P.q_lo = float(np.quantile(p[y == 0], 1 - alpha_conf))       # alert kept if p <= q_lo
    return P


def eye_evidence(out, P):
    """Causal eye evidence per frame: (evidence flag, microsleep flag, 2 s openness, 3 s closed fraction)."""
    rel = (out.ear_c / out.cal_b.clip(lower=0.05)).astype(float)
    g = rel.groupby(out.sid, sort=False)
    open_med = g.transform(lambda x: x.rolling(60, min_periods=10).median()).fillna(1.0)
    closed = (rel < P.ev_closed_rel).astype(float)
    closed_frac = closed.groupby(out.sid, sort=False).transform(lambda x: x.rolling(90, min_periods=10).mean()).fillna(0)
    ev = ((open_med <= P.ev_open) | (closed_frac >= P.ev_closed_frac)).astype(float)
    ev = ev.groupby(out.sid, sort=False).transform(lambda x: x.rolling(P.ev_hold, min_periods=1).max()) > 0
    deep = (rel < P.micro_rel) & (out.valid == 1)
    blk = (~deep).groupby(out.sid, sort=False).cumsum()
    run = deep.astype(int).groupby([out.sid, blk], sort=False).cumsum()
    micro = run >= P.micro_frames
    nar = (open_med <= P.narrow_rel)
    nblk = (~nar).groupby(out.sid, sort=False).cumsum()
    narrow = nar.astype(int).groupby([out.sid, nblk], sort=False).cumsum() >= P.narrow_frames
    return ev.to_numpy(), (micro | narrow).to_numpy(), open_med.to_numpy(), closed_frac.to_numpy(), narrow.to_numpy()


def decide(out, P):
    """Adds p_smooth, uncertainty, conf_set, state, alarm to a prediction table."""
    out = out.copy()
    sid = out.sid.to_numpy()
    ps = smooth(out.p.to_numpy(), sid, P)
    out['p_smooth'] = ps
    # alarm with hysteresis + minimum duration (independent of uncertainty)
    alarm = np.zeros(len(out), bool)
    prev_sid, on, cnt = None, False, 0
    floor = out.p_static.to_numpy() >= P.tau_safe
    w = out.cal_w.to_numpy() if 'cal_w' in out else np.ones(len(out))
    thr = P.tau_on + P.warm_k * (1 - w)          # warm-up threshold (equals tau_on once calibrated)
    for i in range(len(out)):
        if sid[i] != prev_sid:
            prev_sid, on, cnt = sid[i], False, 0
        if on:
            on = ps[i] >= thr[i] - P.hyst
        else:
            cnt = cnt + 1 if ps[i] >= thr[i] else 0
            on = cnt >= P.min_dur
        alarm[i] = on or floor[i]
    out['risk_alarm'] = alarm.astype(int)
    if P.eye_gate and 'ear_c' in out and 'cal_b' in out:
        ev, micro, open_med, closed_frac, narrow = eye_evidence(out, P)
        out['eye_open_2s'], out['eye_closed_3s'] = open_med, closed_frac
        out['microsleep'], out['sustained_narrow'] = micro.astype(int), narrow.astype(int)
        # a full ALARM needs visible eye evidence; a microsleep or sustained narrowing raises it on its own
        alarm = (alarm & ev) | micro
    p = out.p.to_numpy()
    has1 = (1 - p) <= P.q_hi
    has0 = p <= P.q_lo
    both = has1 & has0
    low_q = out.q.to_numpy() < P.min_quality
    sd = np.maximum(out.sd_adapt.to_numpy(), out.sd_static.to_numpy())
    margin = 1 - np.abs(2 * p - 1)
    out['uncertainty'] = np.clip(0.5 * margin + 0.3 * np.minimum(1, sd / 0.15)
                                 + 0.2 * (1 - out.q.to_numpy()), 0, 1)
    out['conf_set'] = np.where(both, 'both', np.where(has1, 'drowsy', np.where(has0, 'alert', 'empty')))
    unc = both | low_q
    state = np.full(len(out), OK, np.int8)
    state[unc] = UNCERTAIN
    state[unc & (ps >= 0.8 * P.tau_on)] = UNCERTAIN_ALERT
    state[ps >= P.tau_on] = UNCERTAIN_ALERT        # elevated risk without eye evidence / during warm-up
    state[out.risk_alarm.to_numpy() == 1] = np.maximum(state[out.risk_alarm.to_numpy() == 1], UNCERTAIN_ALERT)
    state[alarm] = ALARM                    # applied last: never overridden
    out['state'] = state
    out['alarm'] = alarm.astype(int)
    out['warn'] = (state >= UNCERTAIN_ALERT).astype(int)
    return out


def warning_log(out):
    """One row per ALARM episode: start, end, peak probability, trigger."""
    rows = []
    for s, g in out.groupby('sid', sort=False):
        a = g.alarm.to_numpy()
        on = np.flatnonzero(np.diff(np.r_[0, a]) == 1)
        off = np.flatnonzero(np.diff(np.r_[a, 0]) == -1)
        for i, j in zip(on, off):
            seg = g.iloc[i:j + 1]
            rows.append(dict(sid=s, start_s=g.t.iloc[i] / 30, end_s=g.t.iloc[j] / 30,
                             peak_p=float(seg.p.max()), floor_trigger=bool((seg.p_smooth < 0.5).any())))
    return pd.DataFrame(rows)
