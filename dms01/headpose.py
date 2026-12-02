"""Head-pose quality gate for the live webcam test (deployment extension, not part of the scored model).

The reference dataset has eye features only, so the benchmarked model stays EAR-only. With a real
camera, however, looking down (phone, keyboard, dashboard) lowers the upper eyelids and reads as
half-closed eyes. This gate uses the head pitch that the browser computes from the same face
landmarks:

* the driver's own neutral pitch is learned (running median), so camera placement does not matter;
* while the head is tilted down by more than DOWN_DEG, the eye reading is treated as *not
  measurable* instead of *closed*: those frames are skipped, so the model's clock pauses and it
  sees the eyes before and after the glance, joined. (Marking them missing made the cleaning step
  hold the last, already lowered reading; filling them with the open level gave the 60 s feature
  windows a flat, blink-free stretch that raised the risk after the glance.);
* after HOLD frames the system reports a separate LOOKING DOWN warning (eyes off the road): the
  gate never makes the system silent, it names the right hazard;
* a head drop that starts while the eyes are already *closed* is treated as a drowsy nod and is
  not gated, so nodding off is still detected as drowsiness. Lowered (not closed) lids do not
  count: when we look down the eyes move before the head. If the eyes open again while the
  head stays down, the nod is reclassified as looking down.

Everything is causal and per frame (30 fps grid), so live use and offline replay give the same result.
"""
from collections import deque

import numpy as np

DOWN_DEG = 12.0          # head tilted down by more than this, relative to the driver's neutral pitch
HOLD = 60                # 2 s of looking down before the LOOKING DOWN warning
NOD_REL = 0.45           # eyes below 45% of the open level (closed, not just lowered) before the drop = drowsy nod
REOPEN_REL, REOPEN_N = 0.6, 15   # eyes back above 60% of the open level for 0.5 s while down = looking down after all
NEUTRAL_Q = 0.3          # neutral pitch = 30th percentile of head-up frames (robust to frequent looking down)
NEUTRAL_MIN = 90         # frames needed before the neutral pitch is trusted (3 s)


class HeadGate:
    def __init__(self):
        self.neutral = deque(maxlen=1800)       # pitch of non-gated frames (last 60 s)
        self.recent_p = deque(maxlen=5)         # short median filter on the pitch
        self.recent_e = deque(maxlen=30)        # eye openness over the last second
        self.open = deque(maxlen=1800)          # gate's own open-level estimate (q90 of ungated EAR)
        self.run, self.nod, self.reopen = 0, False, 0

    def _open_level(self):
        return float(np.quantile(self.open, 0.9)) if len(self.open) >= NEUTRAL_MIN else np.nan

    def step(self, pitch, ear):
        """One 30 fps frame. Returns (gate_eye, looking_down, rel_pitch_deg)."""
        if pitch is None or np.isnan(pitch):
            self.run, self.nod = 0, False
            self._eye(ear)
            return False, False, np.nan
        self.recent_p.append(pitch)
        p = float(np.median(self.recent_p))
        if len(self.neutral) < NEUTRAL_MIN:
            self.neutral.append(p)
            self._eye(ear)
            return False, False, np.nan
        rel = p - float(np.quantile(self.neutral, NEUTRAL_Q))
        down = rel > DOWN_DEG
        b = self._open_level()
        if down and self.run == 0:              # onset: were the eyes already closed? then it is a nod
            e = [x for x in self.recent_e if not np.isnan(x)]
            self.nod = bool(e) and not np.isnan(b) and float(np.median(e)) < NOD_REL * b
            self.reopen = 0
        elif down and self.nod and ear is not None and not np.isnan(ear) and not np.isnan(b):
            self.reopen = self.reopen + 1 if ear > REOPEN_REL * b else 0
            if self.reopen >= REOPEN_N:         # eyes open with the head down: looking down, not nodding
                self.nod = False
        if down:
            self.run += 1
        else:
            self.run, self.nod = 0, False
            self.neutral.append(p)
        gate = down and not self.nod
        if not gate:
            self._eye(ear)
        return gate, gate and self.run >= HOLD, rel

    def fill(self):
        """Value used for a gated frame: the open level seen so far (q90 of ungated EAR)."""
        return self._open_level()

    def _eye(self, ear):
        x = np.nan if ear is None else float(ear)
        self.recent_e.append(x)
        if not np.isnan(x):
            self.open.append(x)


def apply_gate(ear, pitch):
    """Offline helper on a 30 fps grid: returns (skip, looking_down) flags per frame. Skipped frames are left out of the
    model's input altogether, exactly as the live server does."""
    g = HeadGate()
    skip, down = np.zeros(len(ear), bool), np.zeros(len(ear), bool)
    for i, (x, p) in enumerate(zip(ear, pitch)):
        skip[i], down[i], _ = g.step(p, x)
    return skip, down
