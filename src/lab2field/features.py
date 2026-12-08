"""Window representations.

* F68 / INV: 78 hand-crafted spectral features per 1 s window; F68 = the first 68 (MFCC statistics,
  spectral shape, RMS, crest, kurtosis), INV = 57 features without absolute-level terms (MFCC means
  and RMS removed) and with band-energy ratios, spectral slope and envelope variability added.
  Two implementations exist: :func:`extract78` (librosa, CPU; the field feature bank) and
  :func:`extract78_gpu` (torch, the split ladder). They are not numerically identical and each is
  used only where the paper used it.
* PANNs CNN14: frozen AudioSet network (Kong et al., 2020); 2 s windows at 4096 Hz are upsampled to
  32 kHz and the 2048-d embedding is kept.
"""
from __future__ import annotations

import math

import librosa
import numpy as np
import pywt
import torch
from scipy.stats import kurtosis as scipy_kurtosis

from . import dsp

# --------------------------------------------------------------------------- feature names / subsets
FEATURE_NAMES = (
    [f"MFCC_{i}_mean" for i in range(20)] + [f"MFCC_{i}_std" for i in range(20)] + [f"dMFCC_{i}_mean" for i in range(20)]
    + ["centroid", "bandwidth", "rolloff", "flatness", "zcr", "rms", "crest", "kurtosis"]
    + [f"band_ratio_{i}" for i in range(8)] + ["spec_slope", "env_cv"]
)
F68 = np.arange(68)
INV = np.array([i for i, n in enumerate(FEATURE_NAMES) if (not n.endswith("_mean") or n.startswith("dMFCC")) and n != "rms"])

N_FFT, HOP, N_MFCC = 512, 128, 20
_FREQS = librosa.fft_frequencies(sr=dsp.SR, n_fft=N_FFT)
_MEL_FB = librosa.filters.mel(sr=dsp.SR, n_fft=N_FFT, n_mels=128)
_BAND_EDGES = np.geomspace(dsp.BAND[0], dsp.BAND[1], 9)
_BAND_IDX = [(_FREQS >= lo) & (_FREQS < hi) for lo, hi in zip(_BAND_EDGES[:-1], _BAND_EDGES[1:])]
_PASS = (_FREQS >= dsp.BAND[0]) & (_FREQS <= dsp.BAND[1])


# --------------------------------------------------------------------------- CPU hand-crafted features
def wavelet_denoise(x: np.ndarray, wavelet: str = "db4", level: int = 5) -> np.ndarray:
    """Soft universal-threshold wavelet denoising (noise level from the finest detail band)."""
    c = pywt.wavedec(x, wavelet, level=level)
    sigma = np.median(np.abs(c[-1])) / 0.6745
    thr = sigma * np.sqrt(2 * np.log(max(len(x), 2)))
    c = [c[0]] + [pywt.threshold(ci, thr, mode="soft") for ci in c[1:]]
    return pywt.waverec(c, wavelet)[:len(x)]


def extract78(w: np.ndarray) -> np.ndarray:
    """78 hand-crafted features of one 1 s window at 4096 Hz (librosa implementation)."""
    S = np.abs(librosa.stft(w.astype(np.float32), n_fft=N_FFT, hop_length=HOP)) ** 2
    mag = np.sqrt(S)
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(_MEL_FB @ S), n_mfcc=N_MFCC)
    delta = librosa.feature.delta(mfcc)
    rms = np.sqrt(np.mean(w ** 2))
    P = S.mean(axis=1) + 1e-20
    tot = P[_PASS].sum()
    fe = S[_PASS].sum(axis=0)
    return np.concatenate([
        mfcc.mean(1), mfcc.std(1), delta.mean(1),
        [librosa.feature.spectral_centroid(S=mag, sr=dsp.SR).mean(),
         librosa.feature.spectral_bandwidth(S=mag, sr=dsp.SR).mean(),
         librosa.feature.spectral_rolloff(S=mag, sr=dsp.SR, roll_percent=0.85).mean(),
         librosa.feature.spectral_flatness(S=mag).mean(),
         librosa.feature.zero_crossing_rate(w, frame_length=N_FFT, hop_length=HOP).mean(),
         rms, np.max(np.abs(w)) / (rms + 1e-12), scipy_kurtosis(w)],
        [np.log(P[b].sum() / tot + 1e-12) for b in _BAND_IDX],
        [np.polyfit(np.log(_FREQS[_PASS]), np.log(P[_PASS]), 1)[0], fe.std() / (fe.mean() + 1e-20)],
    ]).astype(np.float32)


def hand_feature_windows(x: np.ndarray) -> np.ndarray:
    """1 s windows (0.5 s hop) of a 4096 Hz signal -> (n, 78): band-pass, wavelet denoising, features."""
    return np.array([extract78(wavelet_denoise(dsp.bandpass(w))) for w in dsp.sliding_windows(x, dsp.SR, dsp.SR // 2)])


def panns_windows(x: np.ndarray, target_rms: float = dsp.TARGET_RMS) -> list[np.ndarray]:
    """Band-pass a 4096 Hz signal, cut 2 s windows with 1 s hop and RMS-normalise each window."""
    xb = dsp.bandpass(x)
    return [dsp.rms_normalize(w, target_rms).astype(np.float32) for w in dsp.sliding_windows(xb, 2 * dsp.SR, dsp.SR)]


# --------------------------------------------------------------------------- PANNs
class PannsEmbedder:
    """Frozen PANNs CNN14 on the GPU. ``embed`` takes (N, 8192) windows at 4096 Hz."""

    def __init__(self, device=None):
        from panns_inference import AudioTagging

        # panns_inference only recognises the exact string 'cuda'; anything else (e.g. 'cuda:0')
        # silently selects the CPU. Pass 'cuda' and verify the choice.
        del device
        self.model = AudioTagging(checkpoint_path=None, device="cuda")
        if self.model.device != "cuda":
            raise SystemExit("PANNs CNN14 did not start on the GPU; refusing to embed on the CPU.")

    def embed(self, windows, batch: int = 64, return_clipwise: bool = False):
        emb, clip = [], []
        for i in range(0, len(windows), batch):
            up = np.stack([dsp.resample(np.asarray(w, dtype=np.float64), dsp.SR, 32000) for w in windows[i:i + batch]])
            c, e = self.model.inference(up.astype(np.float32))
            emb.append(e)
            clip.append(c)
        E = np.concatenate(emb)
        return (E, np.concatenate(clip)) if return_clipwise else E


# --------------------------------------------------------------------------- GPU hand-crafted features
def _dct_matrix(n_mfcc: int, n_mels: int, device) -> torch.Tensor:
    n = torch.arange(n_mels, dtype=torch.float32, device=device).unsqueeze(0)
    k = torch.arange(n_mfcc, dtype=torch.float32, device=device).unsqueeze(1)
    dct = torch.cos(math.pi * k * (2.0 * n + 1.0) / (2.0 * n_mels))
    dct[0] *= 1.0 / math.sqrt(n_mels)
    dct[1:] *= math.sqrt(2.0 / n_mels)
    return dct


def _mel_filterbank(sr: int, n_fft: int, n_mels: int, device) -> torch.Tensor:
    hz_to_mel = lambda f: 2595.0 * math.log10(1.0 + f / 700.0)  # noqa: E731
    mel_to_hz = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)  # noqa: E731
    hz = np.array([mel_to_hz(m) for m in np.linspace(hz_to_mel(0.0), hz_to_mel(sr / 2.0), n_mels + 2)])
    freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)
    fb = np.zeros((n_mels, len(freqs)), dtype=np.float32)
    for i in range(n_mels):
        lo, mid, hi = hz[i], hz[i + 1], hz[i + 2]
        up = (freqs - lo) / max(mid - lo, 1e-12)
        dn = (hi - freqs) / max(hi - mid, 1e-12)
        fb[i] = np.maximum(0.0, np.minimum(up, dn)) * (2.0 / max(hi - lo, 1e-12))
    return torch.tensor(fb, dtype=torch.float32, device=device)


def extract78_gpu(windows: np.ndarray, device, sr: int = dsp.SR, n_fft: int = 512, hop: int = 128,
                  bp_low: float = dsp.BAND[0], bp_high: float = dsp.BAND[1]) -> np.ndarray:
    """Batched 78-d features on the GPU (FFT-mask band-pass, no wavelet denoising). Split ladder only."""
    W = torch.tensor(windows, dtype=torch.float32, device=device)
    N, L = W.shape
    f_rfft = torch.fft.rfftfreq(L, d=1.0 / sr).to(device)
    W_bp = torch.fft.irfft(torch.fft.rfft(W, dim=1) * ((f_rfft >= bp_low) & (f_rfft <= bp_high)).float().unsqueeze(0), n=L, dim=1)

    mag = torch.stft(W_bp, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=torch.hann_window(n_fft, device=device),
                     center=True, return_complex=True).abs()
    S = mag ** 2 + 1e-20
    mel_db = 10.0 * torch.log10(torch.einsum("mf,nft->nmt", _mel_filterbank(sr, n_fft, 128, device), S).clamp_min(1e-10))
    mfcc = torch.einsum("km,nmt->nkt", _dct_matrix(20, 128, device), mel_db)
    dmfcc = (mfcc[:, :, 2:] - mfcc[:, :, :-2]) / 2.0

    freqs = torch.linspace(0.0, sr / 2.0, n_fft // 2 + 1, device=device).view(1, -1, 1)
    mag_sum = mag.sum(dim=1, keepdim=True).clamp_min(1e-12)
    centroid = (freqs * mag).sum(dim=1, keepdim=True) / mag_sum
    bandwidth = torch.sqrt((((freqs - centroid) ** 2) * mag).sum(dim=1, keepdim=True) / mag_sum)
    f_1d = freqs.view(-1)
    rolloff = f_1d[(torch.cumsum(mag, dim=1) >= 0.85 * mag_sum).float().argmax(dim=1)].mean(dim=1, keepdim=True)
    flatness = (torch.exp(torch.log(mag.clamp_min(1e-10)).mean(dim=1)) / mag.mean(dim=1).clamp_min(1e-10)).mean(dim=1, keepdim=True)

    signs = torch.sign(W_bp)
    zcr = ((signs[:, 1:] * signs[:, :-1]) < 0).float().mean(dim=1, keepdim=True)
    rms = torch.sqrt((W_bp ** 2).mean(dim=1, keepdim=True) + 1e-12)
    crest = W_bp.abs().max(dim=1, keepdim=True)[0] / rms
    w_c = W_bp - W_bp.mean(dim=1, keepdim=True)
    var = (w_c ** 2).mean(dim=1, keepdim=True).clamp_min(1e-12)
    kurt = (w_c ** 4).mean(dim=1, keepdim=True) / (var ** 2) - 3.0

    P = S.mean(dim=2)
    pass_idx = (f_1d >= bp_low) & (f_1d <= bp_high)
    tot = P[:, pass_idx].sum(dim=1, keepdim=True).clamp_min(1e-20)
    edges = np.geomspace(bp_low, bp_high, 9)
    band_ratios = torch.cat([torch.log(P[:, (f_1d >= lo) & (f_1d < hi)].sum(dim=1, keepdim=True) / tot + 1e-12)
                             for lo, hi in zip(edges[:-1], edges[1:])], dim=1)
    lx = torch.log(f_1d[pass_idx])
    lx_c = lx - lx.mean()
    ly = torch.log(P[:, pass_idx].clamp_min(1e-20))
    slope = ((ly - ly.mean(dim=1, keepdim=True)) * lx_c.unsqueeze(0)).sum(dim=1, keepdim=True) / (lx_c ** 2).sum()
    fe = S[:, pass_idx, :].sum(dim=1)
    env_cv = fe.std(dim=1, keepdim=True) / (fe.mean(dim=1, keepdim=True) + 1e-12)

    feats = torch.cat([mfcc.mean(dim=2), mfcc.std(dim=2, unbiased=False), dmfcc.mean(dim=2),
                       centroid.squeeze(1).mean(dim=1, keepdim=True), bandwidth.squeeze(1).mean(dim=1, keepdim=True),
                       rolloff, flatness, zcr, rms, crest, kurt, band_ratios, slope, env_cv], dim=1)
    return feats.detach().cpu().numpy()
