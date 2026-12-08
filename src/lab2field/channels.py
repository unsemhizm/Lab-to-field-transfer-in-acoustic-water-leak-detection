"""Simulated recording channels (filters applied to lab windows) for Section 4.2 and Appendix B."""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt

from . import dsp

FS = dsp.SR
PAIRS = {
    "AB": (butter(4, 900, "lowpass", fs=FS, output="sos"), butter(4, 120, "highpass", fs=FS, output="sos")),
    "P2_lp400_bandstop": (butter(4, 400, "lowpass", fs=FS, output="sos"), butter(4, [500, 900], "bandstop", fs=FS, output="sos")),
    "P3_tilt": (butter(1, 500, "lowpass", fs=FS, output="sos"), butter(1, 500, "highpass", fs=FS, output="sos")),
}


def random_channel(w, rng):
    """Random 4th-order low-pass (600-1800 Hz) and/or high-pass (60-250 Hz), each with probability 0.5."""
    if rng.random() < .5:
        w = sosfilt(butter(4, rng.uniform(600, 1800), "lowpass", fs=FS, output="sos"), w)
    if rng.random() < .5:
        w = sosfilt(butter(4, rng.uniform(60, 250), "highpass", fs=FS, output="sos"), w)
    return dsp.rms_normalize(w)


def tilt(windows, contrast_db, sign):
    """Linear-in-frequency EQ tilt; channels A (+1) and B (-1) differ by contrast_db between 50 and 1946 Hz."""
    n = windows.shape[1]
    freq = np.fft.rfftfreq(n, d=1 / FS)
    pos = np.clip((freq - 50.0) / (1946.0 - 50.0), 0.0, 1.0) - 0.5
    gain = np.power(10.0, sign * (contrast_db / 2.0) * pos / 20.0).astype(np.float32)
    out = np.fft.irfft(np.fft.rfft(windows, axis=1) * gain[None, :], n=n, axis=1)
    return np.stack([dsp.rms_normalize(w) for w in out]).astype(np.float32)
