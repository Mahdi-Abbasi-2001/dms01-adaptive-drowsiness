"""Stream-level transforms used for training augmentation and test scenarios."""
import numpy as np
import pandas as pd


def crop_start_drowsy(s, suffix='_crop'):
    """Drop the alert prefix so the stream starts at its first drowsy frame."""
    if not (s.label == 1).any() or (s.label == 0).sum() == 0:
        return None
    i0 = int(np.flatnonzero((s.label == 1).to_numpy())[0])
    if i0 == 0:
        return None
    out = s.iloc[i0:].copy()
    out['sid'] = s.sid.iloc[0] + suffix
    out['t'] = np.arange(len(out))
    return out


def scale(s, k, suffix=None):
    """Affine eye-size change (a 'different driver' with the same behaviour)."""
    out = s.copy()
    out['ear'] = out.ear * k
    out['sid'] = s.sid.iloc[0] + (suffix or f'_x{k:g}')
    return out


def drift(s, k_end=0.85, ramp_frames=3600, suffix='_drift'):
    """Gradual multiplicative drift of the EAR level (e.g. lighting, camera pose)."""
    out = s.copy()
    f = 1 + (k_end - 1) * np.clip(np.arange(len(s)) / ramp_frames, 0, 1)
    out['ear'] = out.ear * f
    out['sid'] = s.sid.iloc[0] + suffix
    return out


def noise(s, sigma, rng, spike_rate=0.002, suffix=None):
    out = s.copy()
    e = out.ear.to_numpy().copy()
    e = e + rng.normal(0, sigma, len(e))
    spikes = rng.random(len(e)) < spike_rate
    e[spikes] = rng.uniform(0.0, 0.9, spikes.sum())
    out['ear'] = e
    out['sid'] = s.sid.iloc[0] + (suffix or f'_n{sigma:g}')
    return out


def drop(s, frac, rng, burst_frac=0.5, suffix=None):
    """Remove observations: random single frames plus random bursts (0.5-3 s)."""
    out = s.copy()
    e = out.ear.to_numpy().copy()
    n = len(e)
    target = int(frac * n)
    m = np.zeros(n, bool)
    nb = int(target * burst_frac)
    while m.sum() < nb:
        L = rng.integers(15, 90)
        a = rng.integers(0, max(1, n - L))
        m[a:a + L] = True
    rest = target - m.sum()
    if rest > 0:
        m[rng.choice(np.flatnonzero(~m), size=rest, replace=False)] = True
    e[m] = np.nan
    out['ear'] = e
    out['sid'] = s.sid.iloc[0] + (suffix or f'_m{frac:g}')
    return out


def webcam_like(s, rng, suffix=None):
    """Mimic a laptop webcam: a lower, varying frame rate resampled to 30 fps with
    sample-and-hold (as the live server does) and a slow camera-angle drift of the EAR level."""
    out = s.copy()
    e = out.ear.to_numpy().copy()
    n = len(e)
    fps = rng.uniform(15, 28)
    src = np.minimum(np.round(np.arange(n) * fps / 30) * 30 / fps, n - 1).astype(int)   # frames the camera delivered
    e = e[src]
    period = rng.uniform(60, 240) * 30
    e = e * (1 + rng.uniform(0.02, 0.06) * np.sin(2 * np.pi * np.arange(n) / period + rng.uniform(0, 6.28)))
    out['ear'] = e
    out['sid'] = s.sid.iloc[0] + (suffix or '_web')
    return out


def training_augment(streams, rng):
    """Original streams + start-drowsy crops + a rescaled copy + a corrupted copy (scale, noise, gaps)."""
    out = []
    for s in streams:
        out.append(s)
        c = crop_start_drowsy(s)
        if c is not None:
            out.append(c)
        k = rng.choice([0.85, 0.9, 1.1, 1.15])
        out.append(scale(s, k, suffix='_augs'))
        # one corrupted copy: eye-size change + sensor noise + missing observations
        k = rng.choice([0.8, 0.85, 0.9, 1.1, 1.15, 1.2])
        a = scale(s, k)
        sig = rng.uniform(0, 0.02)
        if sig > 0.003:
            a = noise(a, sig, rng)
        fr = rng.uniform(0, 0.3)
        if fr > 0.02:
            a = drop(a, fr, rng)
        if rng.random() < 0.5:
            a = webcam_like(a, rng)
        a['sid'] = s.sid.iloc[0] + '_aug'
        out.append(a)
    return pd.concat(out, ignore_index=True)
