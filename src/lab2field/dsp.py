"""Signal processing shared by all pipelines.

All field and lab audio is brought to a common representation before any model sees it:
4096 Hz sampling, 50-1946 Hz band (just below the Nyquist limit of the 4096 Hz field
device), fixed-length windows and per-window RMS normalisation.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfilt, sosfiltfilt

SR = 4096                 # common sampling rate (Hz)
BAND = (50.0, 1946.0)     # common pass band (Hz)
LAB_SR = 8000             # native rate of the lab hydrophone .raw files
TARGET_RMS = 0.05         # per-window RMS after normalisation


# --------------------------------------------------------------------------- readers
def read_lab_raw(path) -> np.ndarray:
    """Lab hydrophone file (32-bit little-endian PCM, 8000 Hz), resampled to 4096 Hz."""
    x, _ = sf.read(str(path), channels=1, samplerate=LAB_SR, subtype="PCM_32", endian="LITTLE")
    return resample(np.asarray(x, dtype=np.float64).ravel(), LAB_SR)


def read_wav(path) -> tuple[np.ndarray, int]:
    """Field WAV (first channel) resampled to 4096 Hz, together with its native rate."""
    x, sr = sf.read(str(path))
    if x.ndim > 1:
        x = x[:, 0]
    return resample(x.astype(np.float64), sr), sr


def header_sample_rate(path) -> int:
    """Sample rate from the WAV header only; no audio is read."""
    return sf.info(str(path)).samplerate


# --------------------------------------------------------------------------- transforms
def resample(x: np.ndarray, sr_in: int, sr_out: int = SR) -> np.ndarray:
    """Polyphase resampling by the exact rational factor sr_out / sr_in."""
    if sr_in == sr_out:
        return x
    f = Fraction(int(sr_out), int(sr_in))
    return resample_poly(x, f.numerator, f.denominator)


def bandpass(x: np.ndarray, sr: int = SR, low: float = BAND[0], high: float = BAND[1], order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth band-pass (upper edge capped at 0.95 x Nyquist)."""
    nyq = sr / 2.0
    sos = butter(order, [low / nyq, min(high, nyq * 0.95) / nyq], btype="band", output="sos")
    return sosfiltfilt(sos, x)


def sliding_windows(x: np.ndarray, win: int, hop: int) -> list[np.ndarray]:
    """Consecutive windows of length ``win`` every ``hop`` samples (incomplete tail dropped)."""
    return [x[i:i + win] for i in range(0, len(x) - win + 1, hop)]


def rms_normalize(w: np.ndarray, target: float = TARGET_RMS) -> np.ndarray:
    return w * (target / (np.sqrt(np.mean(w ** 2)) + 1e-12))


def lowpass(cutoff: float, order: int = 4, sr: int = SR):
    return butter(order, cutoff, "lowpass", fs=sr, output="sos")


def highpass(cutoff: float, order: int = 4, sr: int = SR):
    return butter(order, cutoff, "highpass", fs=sr, output="sos")


def apply_sos(sos, x: np.ndarray) -> np.ndarray:
    """Causal second-order-section filter (used for the simulated recording channels)."""
    return sosfilt(sos, x)


# --------------------------------------------------------------------------- lab background augmentation
def synth_background(rng: np.random.Generator, n: int, sr: int = SR) -> np.ndarray:
    """Synthetic field-like background: pump harmonics, narrow-band noise and coloured noise."""
    t = np.arange(n) / sr
    out = np.zeros(n)
    if rng.random() < 0.8:
        f0 = rng.uniform(15, 150)
        am = 1 + 0.3 * np.sin(2 * np.pi * rng.uniform(0.3, 5) * t)
        for k in range(1, rng.integers(3, 16)):
            f = f0 * k * (1 + rng.normal(0, 0.003))
            if f > BAND[1]:
                break
            out += rng.uniform(0.2, 1.0) / k ** rng.uniform(0.3, 1.5) * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
        out *= am
    if rng.random() < 0.7:
        white = rng.normal(0, 1, n)
        for _ in range(rng.integers(1, 5)):
            fc = rng.uniform(80, 1800)
            bw = fc / rng.uniform(5, 30)
            lo, hi = max(fc - bw / 2, 20), min(fc + bw / 2, sr / 2 * 0.98)
            sos = butter(2, [lo / (sr / 2), hi / (sr / 2)], btype="band", output="sos")
            r = sosfilt(sos, white)
            out += r / (r.std() + 1e-12) * rng.uniform(0.2, 1.0)
    if rng.random() < 0.5:
        spec = np.fft.rfft(rng.normal(0, 1, n))
        f = np.fft.rfftfreq(n, 1 / sr)
        f[0] = f[1]
        c = np.fft.irfft(spec * f ** (rng.uniform(-1.5, 0.0) / 2), n)
        out += c / (c.std() + 1e-12) * rng.uniform(0.1, 0.6)
    if not out.any():
        out = rng.normal(0, 1, n)
    return out / (out.std() + 1e-12)


def random_eq(x: np.ndarray, rng: np.random.Generator, sr: int = SR) -> np.ndarray:
    """Random smooth equaliser (1-3 Gaussian bumps of +/-6 dB on a log-frequency axis) and gain."""
    X = np.fft.rfft(x)
    lf = np.log(np.maximum(np.fft.rfftfreq(len(x), 1 / sr), 1.0))
    curve = np.zeros_like(lf)
    for _ in range(rng.integers(1, 4)):
        c = rng.uniform(np.log(50), np.log(1900))
        curve += rng.uniform(-6, 6) * np.exp(-0.5 * ((lf - c) / rng.uniform(0.2, 0.8)) ** 2)
    y = np.fft.irfft(X * 10 ** (curve / 20), len(x))
    return y * 10 ** (rng.uniform(-10, 10) / 20)


def add_background(windows, noise_pool, p_ref: float, rng: np.random.Generator) -> list[np.ndarray]:
    """Lab background augmentation: mix each window with lab background or synthetic noise, then EQ."""
    out = []
    for w in windows:
        n_len = len(w)
        if rng.random() < 0.5 and len(noise_pool):
            src = noise_pool[rng.integers(len(noise_pool))]
            i = rng.integers(0, len(src) - n_len)
            n = src[i:i + n_len]
            n = n / (n.std() + 1e-12)
        else:
            n = synth_background(rng, n_len)
        level = p_ref * 10 ** (rng.uniform(-15, 5) / 10)
        out.append(random_eq(w + n * np.sqrt(level), rng))
    return out
