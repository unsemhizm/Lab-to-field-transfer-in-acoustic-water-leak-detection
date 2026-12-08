"""Spectrogram inputs for the convolutional models (computed on the GPU)."""
from __future__ import annotations

from fractions import Fraction

import numpy as np
import torch
from scipy.signal import resample_poly


def common_band_log_stft(W: np.ndarray, device, batch: int = 512) -> torch.Tensor:
    """(N, 8192) common-band windows -> (N, 1, 129, 129) log-magnitude STFT scaled to [0, 1] per window.

    Hann window 256, hop 64, centred frames.
    """
    W_t = torch.as_tensor(W, dtype=torch.float32, device=device)
    win = torch.hann_window(256, device=device)
    out = []
    for i in range(0, len(W_t), batch):
        mag = torch.stft(W_t[i:i + batch], n_fft=256, hop_length=64, win_length=256, window=win,
                         center=True, return_complex=True).abs()
        db = 20.0 * torch.log10(mag.clamp_min(1e-7))
        mn, mx = db.amin(dim=(1, 2), keepdim=True), db.amax(dim=(1, 2), keepdim=True)
        out.append(((db - mn) / (mx - mn).clamp_min(1e-6)).unsqueeze(1))
    return torch.cat(out, dim=0)


def minmax_per_window(S: np.ndarray) -> np.ndarray:
    """Scale each precomputed lab spectrogram (n, F, T) to [0, 1] (LeakNet input convention)."""
    S = np.asarray(S, dtype=np.float32)
    mn = S.min(axis=(1, 2), keepdims=True)
    mx = S.max(axis=(1, 2), keepdims=True)
    return (S - mn) / np.where((mx - mn) > 1e-8, mx - mn, 1.0)


def field_hydrophone_specs_8k(signals_with_sr, device) -> tuple[torch.Tensor, list[int]]:
    """Field WAVs at native rate -> 8 kHz, 1 s windows with 0.5 s hop -> (N, 1, 257, 63) log-STFT in [0, 1].

    Hamming window 512, hop 128 (the LeakNet hydrophone representation). Returns the tensor and the
    number of windows of each recording, in input order.
    """
    waves, counts = [], []
    for raw, sr in signals_with_sr:
        f = Fraction(8000, int(sr))
        x = resample_poly(np.asarray(raw, dtype=np.float64), f.numerator, f.denominator).astype(np.float32)
        starts = range(0, len(x) - 8000 + 1, 4000)
        waves.extend(x[s:s + 8000] for s in starts)
        counts.append(len(starts))
    W = torch.tensor(np.stack(waves), dtype=torch.float32, device=device)
    mag = torch.stft(W, n_fft=512, hop_length=128, win_length=512, window=torch.hamming_window(512, device=device),
                     center=True, return_complex=True).abs()
    db = 20.0 * torch.log10(mag.clamp_min(1e-10))
    mn, mx = db.amin(dim=(1, 2), keepdim=True), db.amax(dim=(1, 2), keepdim=True)
    return ((db - mn) / (mx - mn).clamp_min(1e-8)).unsqueeze(1), counts
