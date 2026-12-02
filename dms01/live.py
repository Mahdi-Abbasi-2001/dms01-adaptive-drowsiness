"""Live inference for a webcam EAR stream (incremental).

The browser sends (timestamp, EAR) samples at whatever frame rate the camera gives.
They are resampled once, incrementally, to the 30 fps time base the system was trained
on (gaps > 0.1 s become missing frames). Each update scores only the frames that are
new since the previous update:

* features of a frame depend only on the previous FEAT_WIN frames, so they are computed
  on that tail only;
* the self-calibration is a persistent ``CalibratorState`` that learns from every frame
  of the session since the last reset, exactly as in the offline evaluation;
* smoothing, hysteresis and the eye-evidence rules run on the last DEC_WIN frames.

For comparison every new frame is also scored with adaptation switched off.
"""
import dataclasses
import threading
import time

import numpy as np
import pandas as pd

from .calibrator import CENTERS, CalibratorState, OFF
from .decision import decide
from .features import calibrated_features_tail, raw_features_tail
from .headpose import HeadGate
from .quality import clean

FPS = 30
FEAT_WIN = 2400         # 80 s: covers the longest feature window (60 s) plus its lags
DEC_WIN = 1800          # 60 s of per-frame outputs for smoothing, hysteresis and eye evidence
LAG_S = 0.15            # resample only up to slightly behind the newest sample
CAL_COLS = ('cal_b', 'cal_c', 'cal_w', 'cal_br', 'cal_status', 'cal_profile')


class LiveSession:
    def __init__(self, system):
        """``system``: a trained DMSSystem (shared between sessions) or a path to one."""
        from .pipeline import DMSSystem
        self.sys = system if isinstance(system, DMSSystem) else DMSSystem.load(system)
        self.lock = threading.Lock()
        self.ilock = threading.Lock()                      # one inference at a time per session (calibrator is stateful)
        self.reset()

    def reset(self):
        with self.lock:
            self.t, self.e, self.pt = [], [], []
            self.t0 = self.next_g = None
            self.g_t, self.g_e = [], []
            self.rel_pitch, self.down_now = np.nan, False
            self.gate = HeadGate()                         # live-only head-pose quality gate
            # one webcam session = one person: the "reset session" button is the driver change, so the
            # automatic switch detector is off here (head pose / acted narrowing looked like a new driver)
            self.cal = CalibratorState(self.sys.prior, dataclasses.replace(self.sys.cal_params, detect_switch=False))
            self.cal_cols = {k: [] for k in CAL_COLS}
            self.events, self.rows = [], None
            self.done = 0
            self.state = dict(ready=False)

    def add(self, samples):
        with self.lock:
            for s in samples:
                t = float(s['t'])
                if self.t0 is None:
                    self.t0 = self.next_g = t
                if self.t and t <= self.t[-1]:
                    continue
                self.t.append(t)
                e, hp = s.get('ear'), s.get('pitch')
                self.e.append(np.nan if e is None else float(e))
                self.pt.append(np.nan if hp is None else float(hp))
            if len(self.t) > 4000:                         # raw samples only need a short memory
                self.t, self.e, self.pt = self.t[-2000:], self.e[-2000:], self.pt[-2000:]

    def _extend_grid(self):
        """Append newly completed 30 fps grid frames; returns how many were added."""
        t, e = np.asarray(self.t), np.asarray(self.e)
        if len(t) < 2:
            return 0
        g = np.arange(self.next_g, t[-1] - LAG_S, 1 / FPS)
        if not len(g):
            return 0
        idx = np.clip(np.searchsorted(t, g), 1, len(t) - 1)
        near = np.where(np.abs(t[idx - 1] - g) < np.abs(t[idx] - g), idx - 1, idx)
        ear = e[near].copy()
        far = np.abs(t[near] - g) > 0.1
        ear[far] = np.nan
        pitch = np.asarray(self.pt)[near]
        pitch[far] = np.nan
        # head pose: while looking down the eyes are "not measurable", not "closed" (see headpose.py). Those frames are
        # skipped: the model's clock pauses and it sees the eyes before and after the glance, joined. (Filling them with
        # the open level gave the 60 s feature windows a flat, blink-free stretch that raised the risk afterwards.)
        keep = np.ones(len(g), bool)
        for i in range(len(g)):
            gate, self.down_now, self.rel_pitch = self.gate.step(pitch[i], ear[i])
            keep[i] = not gate
        self.g_t += list(g[keep])
        self.g_e += list(ear[keep])
        self.next_g = g[-1] + 1 / FPS
        return int(keep.sum())

    def infer(self):
        with self.ilock:
            return self._infer()

    def _infer(self):
        with self.lock:
            self._extend_grid()
            n = len(self.g_t)
            k = n - self.done                              # frames not yet scored
            if n < FPS or k == 0:
                if self.state.get('ready'):               # nothing new to score (e.g. looking down): update the status only
                    st = self.state['state']
                    self.state = dict(self.state, looking_down=bool(self.down_now),
                                      state=4 if self.down_now and st < 3 else (0 if st == 4 else st),
                                      head_pitch=None if np.isnan(self.rel_pitch) else round(float(self.rel_pitch), 1))
                return self.state
            self.done = n
            w0 = max(0, n - (FEAT_WIN + k))
            gt, ge = np.array(self.g_t[w0:]), np.array(self.g_e[w0:])
        S = self.sys
        tic = time.perf_counter()
        df = pd.DataFrame(dict(sid='live', drv='live', gl='', sc='', t=np.arange(len(gt)) + w0, ear=ge,
                               label=np.nan, session='live'))
        c = clean(df)
        k = min(k, len(c))
        new = slice(len(c) - k, len(c))
        Xr = raw_features_tail(c, k)                              # features of the new frames only
        p_s_raw, sd_s = S.static.predict(Xr)
        # persistent self-calibration: learns from the new frames, never forgets the session
        o, ev = self.cal.run(c.ear_c.to_numpy()[new], c.valid.to_numpy()[new], c.q.to_numpy()[new], p_s_raw)
        for col in CAL_COLS:
            self.cal_cols[col] += list(o[col])
        self.events += [dict(e, t_s=round(e['t'] / FPS, 1)) for e in ev]
        cal = pd.DataFrame({col: self.cal_cols[col][-len(c):] for col in CAL_COLS}, index=c.index)
        off = pd.DataFrame(dict(cal_b=S.prior.mu_b, cal_c=S.prior.mu_c, cal_w=0.0, cal_br=getattr(S.prior, 'mu_br', 15.0),
                                cal_status=OFF, cal_profile=0),
                           index=c.index)
        p_on, sd_on = S.main.predict(pd.concat([Xr, calibrated_features_tail(pd.concat([c, cal], axis=1), k)], axis=1))
        p_off, _ = S.main.predict(pd.concat([Xr, calibrated_features_tail(pd.concat([c, off], axis=1), k)], axis=1))
        rec = c.iloc[new][['ear', 'ear_c', 'valid', 'q', 'gap']].copy()
        for col in CAL_COLS:
            rec[col] = cal[col].to_numpy()[new]
        rec['p_static'], rec['sd_static'] = S.cal_static.predict(p_s_raw), sd_s
        rec['p'], rec['sd_adapt'], rec['p_off'] = S.cal_main.predict(p_on), sd_on, S.cal_main.predict(p_off)
        rec['g_t'] = gt[new]
        rows = rec if self.rows is None else pd.concat([self.rows, rec], ignore_index=True)
        self.rows = rows.iloc[-DEC_WIN:].reset_index(drop=True)
        h = self.rows.assign(sid='live')
        out = decide(h, S.decision)
        out_off = decide(h.assign(p=h.p_off, cal_b=S.prior.mu_b, cal_c=S.prior.mu_c, cal_w=1.0), S.decision)
        ms = (time.perf_counter() - tic) * 1000
        self.state = self._pack(h.g_t.to_numpy(), out, out_off, ms, k)
        return self.state

    def _reason(self, last):
        """Why the current frame is an ALARM (for the live display)."""
        if int(last.state) != 3:
            return ''
        if int(last.get('sustained_narrow', 0)):
            return 'eyes narrowed for 5 s'
        if int(last.get('microsleep', 0)):
            return 'eyes closed for 1.5 s (microsleep)'
        if float(last.p_static) >= self.sys.decision.tau_safe:
            return 'high risk from the frozen safety model'
        return 'elevated risk with visibly narrowed eyes'

    def _pack(self, gt, out, out_off, ms, k):
        S, H = self.sys, self.cal.H
        last, lo = out.iloc[-1], out_off.iloc[-1]
        st = out.state.to_numpy().copy()
        if self.down_now and st[-1] < 3:
            st[-1] = 4                                     # 4 = LOOKING DOWN
        h, ho = out.iloc[::3], out_off.iloc[::3]                 # 10 Hz history for the chart
        f = lambda s: [None if pd.isna(v) else round(float(v), 4) for v in s]
        hist = H.h.reshape(-1, 5).sum(1)                         # 60 bins of 0.01 EAR
        centers = CENTERS.reshape(-1, 5).mean(1)
        return dict(
            ready=True, t=round(float(gt[-1] - self.t0), 2), session_s=round(len(self.g_t) / FPS, 1),
            p=round(float(last.p_smooth), 3), uncertainty=round(float(last.uncertainty), 3),
            state=int(st[-1]), alarm=int(last.alarm), warn=int(last.warn), looking_down=bool(self.down_now),
            head_pitch=None if np.isnan(self.rel_pitch) else round(float(self.rel_pitch), 1),
            p_off=round(float(lo.p_smooth), 3), state_off=int(lo.state),
            cal_b=round(float(last.cal_b), 4), cal_c=round(float(last.cal_c), 4), cal_w=round(float(last.cal_w), 3),
            cal_status=int(last.cal_status), cal_profile=int(last.cal_profile), quality=round(float(last.q), 3),
            eye_open_2s=None if pd.isna(last.get('eye_open_2s')) else round(float(last.eye_open_2s), 3),
            microsleep=int(last.get('microsleep', 0)) and not int(last.get('sustained_narrow', 0)),
            sustained_narrow=int(last.get('sustained_narrow', 0)), infer_ms=round(ms, 1), frames_scored=int(k),
            alarm_reason=self._reason(last),
            tau_on=round(float(self.sys.decision.tau_on), 3), ev_open=round(float(self.sys.decision.ev_open), 3),
            history_s=round(min(len(self.g_t), 1800) / FPS, 1), blinks_seen=int(H.nb),
            learned=dict(n_frames=int(H.n), minutes=round(H.n / FPS / 60, 2),
                         prior_b=round(S.prior.mu_b, 4), prior_sd=round(S.prior.sd_b, 4), prior_c=round(S.prior.mu_c, 4),
                         hist_x=[round(float(x), 3) for x in centers], hist_y=[int(v) for v in hist]),
            events=[dict(t=e['t_s'], kind=e['kind']) for e in self.events[-12:]],
            hist=dict(t=[round(float(x), 2) for x in (gt - gt[-1])[::3]],
                      ear=f(h.ear), b=f(h.cal_b), c=f(h.cal_c), p=f(h.p_smooth), p_off=f(ho.p_smooth),
                      state=[int(x) for x in st[::3]], state_off=[int(x) for x in ho.state]))
