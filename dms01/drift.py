"""Label-free change detection and a driver profile bank."""
import numpy as np


class PageHinkley:
    """Two-sided Page-Hinkley test on a scalar stream."""

    def __init__(self, delta=0.01, lam=4.0, min_n=300):
        self.delta, self.lam, self.min_n = delta, lam, min_n
        self.reset()

    def reset(self):
        self.n, self.mean = 0, 0.0
        self.up = self.up_min = 0.0
        self.dn = self.dn_max = 0.0

    def update(self, x):
        """Returns +1 (upward shift), -1 (downward shift) or 0."""
        self.n += 1
        self.mean += (x - self.mean) / self.n
        self.up += x - self.mean - self.delta
        self.up_min = min(self.up_min, self.up)
        self.dn += x - self.mean + self.delta
        self.dn_max = max(self.dn_max, self.dn)
        if self.n < self.min_n:
            return 0
        if self.up - self.up_min > self.lam:
            return 1
        if self.dn_max - self.dn > self.lam:
            return -1
        return 0


QS = np.linspace(0.1, 0.9, 9)


def qvec(x):
    return np.quantile(x, QS)


def w1(a, b):
    """1-Wasserstein distance between two distributions given by quantile vectors."""
    return float(np.mean(np.abs(a - b)))


class ProfileBank:
    """Stores calibration states of drivers seen in this vehicle session."""

    def __init__(self, match_dist=0.012):
        self.match_dist = match_dist
        self.profiles = []          # list of dict(q=quantile vector, state=tuple)

    def store(self, pid, q, state):
        for p in self.profiles:
            if p['id'] == pid:
                p['q'], p['state'] = q, state
                return
        self.profiles.append(dict(id=pid, q=q, state=state))

    def match(self, q):
        if not self.profiles:
            return None, np.inf
        d = [w1(q, p['q']) for p in self.profiles]
        i = int(np.argmin(d))
        return (self.profiles[i] if d[i] < self.match_dist else None), d[i]
