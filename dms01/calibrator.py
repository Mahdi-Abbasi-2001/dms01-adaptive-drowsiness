"""Label-free, safety-guarded self-calibration of a driver's eye baseline.

Each driver *profile* keeps a histogram of the driver's valid EAR observations over
the session. The open-eye baseline ``b`` is its 90th percentile; the closed-eye level
``c`` is the median bottom of the driver's detected blinks (shrunk toward the population
value until enough blinks are seen, so rare blinkers are not mis-calibrated). Using an upper quantile of the *whole* history means
the system never assumes the driver starts alert (drowsy drivers still open their
eyes between closures) and changes slowly, so a drowsy episode cannot quickly be
"learned as normal". During warm-up the estimate is shrunk toward a population prior
fitted on training drivers only.

Safety layers:
  * anchor gate     - frames the frozen static anchor is confident are drowsy are not
                      added to the profile (optional, ``gate_p``);
  * rollback        - if the anchor raises sustained confident alarms while the
                      baseline has sunk, the profile is restored to an older snapshot
                      and learning is frozen for a cooldown period;
  * switch / return - a Page-Hinkley test on the open-eye level detects a driver
                      change; the profile bank restores a returning driver's
                      histogram (no catastrophic forgetting) or starts a new one.

Status codes: 0 ACTIVE, 1 LIMITED (gated / low quality), 2 FROZEN (after rollback),
3 RESET (driver change being resolved), 4 OFF (adaptation disabled).
"""
from collections import deque
from dataclasses import dataclass

import numpy as np
import pandas as pd


ACTIVE, LIMITED, FROZEN, RESET, OFF = 0, 1, 2, 3, 4
STATUS_NAMES = {ACTIVE: 'ACTIVE', LIMITED: 'LIMITED', FROZEN: 'FROZEN', RESET: 'RESET', OFF: 'OFF'}
EDGES = np.linspace(0.0, 0.6, 301)
CENTERS = (EDGES[:-1] + EDGES[1:]) / 2
SW_QS = np.array([0.5, 0.6, 0.7, 0.8, 0.9])
BR_FRAMES = 1800             # blink rates are per minute (30 fps)


@dataclass
class Prior:
    mu_b: float
    sd_b: float
    mu_c: float
    sd_c: float
    mu_br: float = 15.0          # population blink rate (blinks per minute); default for models saved before it existed

    @staticmethod
    def fit(df):
        v = df[df.valid == 1]
        b = v.groupby('sid').ear_c.quantile(0.9)
        bb = {sid: blink_bottoms(g.ear_c.to_numpy(), b[sid]) for sid, g in v.groupby('sid')}
        c = pd.Series({sid: h.closed_level() for sid, h in bb.items()}).dropna()
        br = pd.Series({sid: bb[sid].nb / (len(g) / BR_FRAMES) for sid, g in v.groupby('sid') if len(g) >= BR_FRAMES})
        return Prior(float(b.mean()), float(max(b.std(), 0.01)), float(c.mean()), float(max(c.std(), 0.01)),
                     float(br.median()) if len(br) else 15.0)


@dataclass
class CalParams:
    tau_b: float = 0.9
    tau_c: float = 0.05
    n0: float = 300.0           # prior strength (frames)
    gate_p: float = 1.01        # anchor-confidence gate (>1 disables)
    q_min: float = 0.8
    snap_every: int = 300
    rb_win: int = 900
    rb_alarm_frac: float = 0.6
    rb_drop: float = 0.015
    rb_freeze: int = 1800
    rb_p: float = 0.8
    rb_min_n: float = 1800.0
    sw_win: int = 600           # recent window compared with the profile (20 s)
    sw_dist: float = 0.03       # mean |quantile difference| that signals a different driver
    sw_persist: int = 20        # consecutive 1 s checks above threshold
    sw_min_n: float = 1800.0
    sw_keep: float = 0.15       # fraction of history kept after a detected switch
    match_dist: float = 0.012
    detect_switch: bool = True
    n0_br: float = 1800.0       # prior strength of the personal blink rate (frames): one minute of the population value
    adapt: bool = True


BLINK_START, BLINK_END, BLINK_MAX = 0.75, 0.85, 150   # dip below 75% of the open level, back above 85%
C_PRIOR_BLINKS = 5.0                                    # prior strength of the closed level, in blinks


class Hist:
    """EAR histogram of one driver profile plus the bottoms of that driver's detected blinks."""
    __slots__ = ('h', 'n', 'hb', 'nb', 'in_blink', 'cur_min', 'dur')

    def __init__(self, h=None, hb=None):
        self.h = np.zeros(len(CENTERS)) if h is None else h.copy()
        self.n = float(self.h.sum())
        self.hb = np.zeros(len(CENTERS)) if hb is None else hb.copy()
        self.nb = float(self.hb.sum())
        self.in_blink, self.cur_min, self.dur = False, 1.0, 0

    def track_blink(self, x, b):
        """Record the bottom of each eye closure (relative to the current open level b)."""
        if not self.in_blink:
            if x < BLINK_START * b:
                self.in_blink, self.cur_min, self.dur = True, x, 0
        else:
            self.cur_min, self.dur = min(self.cur_min, x), self.dur + 1
            if x > BLINK_END * b or self.dur > BLINK_MAX:
                i = min(max(int(self.cur_min / 0.002), 0), len(CENTERS) - 1)
                self.hb[i] += 1
                self.nb += 1
                self.in_blink = False

    def closed_level(self):
        """Median blink bottom (NaN until a blink has been seen)."""
        if self.nb == 0:
            return np.nan
        return float(CENTERS[np.searchsorted(np.cumsum(self.hb), 0.5 * self.nb)])

    def add(self, x):
        i = min(max(int(x / 0.002), 0), len(CENTERS) - 1)
        self.h[i] += 1
        self.n += 1

    def quantile(self, q):
        if self.n == 0:
            return np.nan
        cs = np.cumsum(self.h)
        return float(CENTERS[np.searchsorted(cs, q * self.n)])

    def qvec(self):
        return np.array([self.quantile(q) for q in np.linspace(0.1, 0.9, 9)])

    def copy(self):
        return Hist(self.h, self.hb)

    def scaled(self, k):
        return Hist(self.h * k, self.hb * k)


def blink_bottoms(x, b):
    """Offline helper: blink bottoms of a stream given its open level b (used for the population prior)."""
    H = Hist()
    for v in x:
        H.track_blink(v, b)
    return H


def run_calibrator(df, p_anchor, prior, params=CalParams()):
    """Run over every session (or stream) of ``df`` in row order (= time order)."""
    outs, events = [], []
    key = 'session' if 'session' in df else 'sid'
    x, v, q, pa = df.ear_c.to_numpy(), df.valid.to_numpy(), df.q.to_numpy(), np.asarray(p_anchor)
    for sid, idx in df.groupby(key, sort=False).indices.items():
        o, ev = _run_one(x[idx], v[idx], q[idx], pa[idx], prior, params)
        outs.append(pd.DataFrame(o, index=df.index[idx]))
        for e in ev:
            e['session'] = sid
        events += ev
    return pd.concat(outs).loc[df.index], events


def _shrink(v, n, mu, n0):
    return mu if np.isnan(v) else (n0 * mu + n * v) / (n0 + n)


def _upper(H):
    return np.array([H.quantile(qq) for qq in SW_QS])


def _run_one(x, valid, q, pa, prior, P):  # batch = one call on the whole session
    return CalibratorState(prior, P).run(x, valid, q, pa)


class CalibratorState:
    """The calibrator as a persistent object: ``run`` can be called repeatedly on
    consecutive chunks of one session (live use) and gives exactly the same result as
    one call on the whole session (batch evaluation)."""

    def __init__(self, prior, P):
        self.prior, self.P = prior, P
        self.H = Hist()
        self.t = 0
        self.frozen_until = -1
        self.snaps = deque(maxlen=P.rb_win // P.snap_every + 2)
        self.alarm_win = deque(maxlen=P.rb_win)
        self.recent = deque(maxlen=P.sw_win)
        self.sw_cnt = self.ret_cnt = 0
        self.bank = {}                              # profile id -> Hist
        self.pid, self.next_pid = 0, 1
        self.b_prev = prior.mu_b

    def run(self, x, valid, q, pa):
        P, prior = self.P, self.prior
        N = len(x)
        cb, cc, cw, cbr = np.empty(N), np.empty(N), np.empty(N), np.empty(N)
        mu_br, n0_br = getattr(prior, 'mu_br', 15.0), getattr(P, 'n0_br', 1800.0)
        st, pid_arr = np.empty(N, np.int8), np.empty(N, np.int16)
        events = []
        H, bank, snaps, alarm_win, recent = self.H, self.bank, self.snaps, self.alarm_win, self.recent
        pid, next_pid, frozen_until, sw_cnt, ret_cnt = self.pid, self.next_pid, self.frozen_until, self.sw_cnt, self.ret_cnt
        for i in range(N):
            t = self.t + i
            ok = valid[i] == 1 and q[i] >= P.q_min
            alarm_win.append(pa[i] >= P.rb_p)
            if not P.adapt:
                status = OFF
            elif t < frozen_until:
                status = FROZEN
            elif ok and pa[i] < P.gate_p:
                status = ACTIVE
                H.add(x[i])
                H.track_blink(x[i], self.b_prev)
                recent.append(x[i])
                if P.detect_switch and t % 30 == 0 and len(recent) == recent.maxlen:
                    qr = np.quantile(np.fromiter(recent, float), SW_QS)
                    d_cur = float(np.mean(np.abs(qr - _upper(H)))) if H.n > P.sw_min_n else 0.0
                    # returning driver: a banked profile explains the recent data much better
                    best, d_best = None, np.inf
                    for k, Hb in bank.items():
                        d = float(np.mean(np.abs(qr - _upper(Hb))))
                        if d < d_best:
                            best, d_best = k, d
                    ret_cnt = ret_cnt + 1 if (best is not None and d_best < P.match_dist and d_best < 0.5 * d_cur) else 0
                    calm = np.mean(alarm_win) < 0.5
                    sw_cnt = sw_cnt + 1 if (H.n > P.sw_min_n and d_cur > P.sw_dist and calm) else 0
                    if ret_cnt >= P.sw_persist // 2:
                        bank[pid] = H.copy()
                        H, pid = bank.pop(best).copy(), best
                        for xx in recent:
                            H.add(xx)
                        events.append(dict(t=t, kind='restore', profile=pid, dist=round(d_best, 4)))
                        sw_cnt = ret_cnt = 0
                        status = RESET
                    elif sw_cnt >= P.sw_persist:
                        # soft reset: bank the old profile, keep only a fraction of its history
                        bank[pid] = H.copy()
                        events.append(dict(t=t, kind='switch', profile=pid, new_profile=next_pid, dist=round(d_cur, 4)))
                        H = H.scaled(P.sw_keep)
                        for xx in recent:
                            H.add(xx)
                        pid, next_pid = next_pid, next_pid + 1
                        sw_cnt = 0
                        snaps.clear()
                        status = RESET
            else:
                status = LIMITED

            b = _shrink(H.quantile(P.tau_b), H.n, prior.mu_b, P.n0)
            c = _shrink(H.closed_level(), H.nb, prior.mu_c, C_PRIOR_BLINKS)
            self.b_prev = b

            if P.adapt:
                if t % P.snap_every == 0 and H.n >= P.rb_min_n:   # only converged profiles
                    snaps.append((t, H.copy(), b))
                if status == ACTIVE and len(alarm_win) == P.rb_win and snaps:
                    t0, H0, b0 = snaps[0]
                    if t - t0 >= P.rb_win - P.snap_every and np.mean(alarm_win) > P.rb_alarm_frac \
                            and b < b0 - P.rb_drop:
                        H = H0.copy()
                        b = _shrink(H.quantile(P.tau_b), H.n, prior.mu_b, P.n0)
                        c = _shrink(H.closed_level(), H.nb, prior.mu_c, C_PRIOR_BLINKS)
                        self.b_prev = b
                        frozen_until = t + P.rb_freeze
                        events.append(dict(t=t, kind='rollback', to=t0))
                        status = FROZEN
            cb[i], cc[i] = b, c
            # personal blink rate (blinks per minute over the frames the profile has learned from): the driver's own
            # normal, shrunk toward the population while little is known; whole-history, so a drowsy spell moves it slowly
            cbr[i] = _shrink(H.nb / H.n * BR_FRAMES if H.n > 0 else np.nan, H.n, mu_br, n0_br)
            cw[i] = H.n / (P.n0 + H.n)
            st[i], pid_arr[i] = status, pid
        self.H, self.pid, self.next_pid, self.frozen_until, self.sw_cnt, self.ret_cnt = H, pid, next_pid, frozen_until, sw_cnt, ret_cnt
        self.t += N
        return dict(cal_b=cb, cal_c=cc, cal_w=cw, cal_br=cbr, cal_status=st, cal_profile=pid_arr), events
