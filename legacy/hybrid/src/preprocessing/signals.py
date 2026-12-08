import numpy as np
import librosa
import soundfile as sf
from vmdpy import VMD
from sklearn.preprocessing import StandardScaler
import joblib

def window_signal(signal, window_size, overlap):
    """
    Split a 1-D signal into windows of the given size and overlap.
    Returns: list of 1D numpy arrays
    """
    step = int(window_size * (1 - overlap))
    windows = []
    for i in range(0, len(signal) - window_size + 1, step):
        windows.append(signal[i:i + window_size])
    return windows

def apply_vmd_to_window(window, K=10, alpha=2000, tau=0, tol=1e-7, corr_thresh=0.1):
    """
    Apply VMD to one window (e.g. 8000 samples = 1 s) and remove noise.
    """
    u, u_hat, omega = VMD(window, alpha, tau, K, 0, 1, tol)
    
    valid_imfs = []
    for i in range(K):
        corr = np.corrcoef(u[i, :], window)[0, 1]
        if abs(corr) > corr_thresh:
            valid_imfs.append(i)
            
    if len(valid_imfs) > 0:
        denoised = np.sum(u[valid_imfs, :], axis=0)
    else:
        denoised = window
        
    return denoised

def get_spectrogram(signal, sr=8000, n_fft=512, hop_length=128, win_length=512):
    """
    STFT dB-magnitude spectrogram of a time series.
    Parameters: hop_length=128 -> 63 time frames (8000/128), win_length=512=n_fft (valid upper limit).
    Output: (257, 63), enough time and frequency resolution for the CNN.
    Note: win_length > n_fft is invalid; hop_length=512 would leave only 16 time frames.
    """
    D = librosa.stft(signal, n_fft=n_fft, hop_length=hop_length, win_length=win_length, window='hamming')
    spectrogram = np.abs(D)
    spectrogram_db = librosa.amplitude_to_db(spectrogram, ref=1.0, top_db=None)
    
    # optional resize to 128x128 for the CNN (can also be done inside the model)
    # import cv2
    # spectrogram_db = cv2.resize(spectrogram_db, (128, 128))
    
    return spectrogram_db

def preprocess_acoustic(filepath, sample_rate=8000, window_sec=1.0, overlap=0.5):
    """
    Read a whole acoustic file, cut it into windows and apply VMD and STFT to every window.
    Returns: List of spectrograms (one per window)
    """
    raw_signal, sr = sf.read(filepath, channels=1, samplerate=sample_rate, subtype='PCM_32', endian='LITTLE')
    
    assert sr == sample_rate, f"Critical error: acoustic sample rate is {sr}, expected {sample_rate}"
    
    window_size = int(window_sec * sample_rate)
    windows = window_signal(raw_signal, window_size, overlap)
    
    spectrograms = []
    for w in windows:
        denoised_w = apply_vmd_to_window(w)
        spec = get_spectrogram(denoised_w)
        spectrograms.append(spec)
        
    return spectrograms

def preprocess_timeseries(filepath, window_sec=1.0, overlap=0.5):
    """
    Read an accelerometer or pressure signal (CSV), downsample it and cut it into windows.
    Returns: List of 1D numpy arrays (one per window)
    """
    import pandas as pd
    from scipy.signal import resample_poly
    df = pd.read_csv(filepath)
    
    time_col = df.iloc[:, 0].values
    diffs = np.diff(time_col)
    original_sr = 1.0 / np.median(diffs)
    
    if df.shape[1] >= 2:
        raw_signal = df.iloc[:, 1].values
    else:
        raw_signal = df.iloc[:, 0].values
        
    # sample-rate sanity check (catches the earlier 8000 / 25600 mix-up)
    assert 20000 < original_sr < 30000, f"Unexpected sample rate: {original_sr:.0f} Hz (expected 20k-30k)"

    # duration sanity check (against the observed range)
    duration = len(raw_signal) / original_sr
    assert 30.0 < duration < 45.0, f"Unexpected duration: {duration:.2f} s (expected 30-45 s)"
    
    # safe downsampling from 25600 Hz to 800 Hz (factor 32) to avoid an LSTM bottleneck
    target_sr = 800
    down_factor = int(round(original_sr / target_sr))
    
    # resample_poly is applied to the whole signal BEFORE windowing
    downsampled_signal = resample_poly(raw_signal, up=1, down=down_factor)
    
    window_size = int(window_sec * target_sr)
    windows = window_signal(downsampled_signal, window_size, overlap)
    
    return windows

def save_scaler(scaler, path):
    joblib.dump(scaler, path)

def load_scaler(path):
    return joblib.load(path)


# ─── FIELD DATA PREPROCESSING ──────────────────────────────────────────────────

def preprocess_acoustic_field(filepath, target_sr=8000, window_sec=1.0, overlap=0.5):
    """
    Resample a field hydrophone WAV (4096 or 8092 Hz) to target_sr,
    then apply exactly the same VMD + STFT chain as the lab pipeline.
    Exact rational ratio with fractions.Fraction; resample_poly provides anti-aliasing.
    Returns: list of 2D spectrograms (one per window)
    """
    from fractions import Fraction
    from scipy.signal import resample_poly

    raw_signal, native_sr = sf.read(filepath)
    if raw_signal.ndim > 1:
        raw_signal = raw_signal[:, 0]  # stereo -> mono

    # sample-rate check: catches unexpected header values (e.g. a corrupt WAV -> 44100)
    assert native_sr in (4096, 8092, 8000), \
        f"Unexpected hydrophone sample rate: {native_sr} Hz (expected 4096 / 8092 / 8000)"

    if native_sr != target_sr:
        frac = Fraction(target_sr, native_sr)
        raw_signal = resample_poly(raw_signal.astype(np.float64),
                                   up=frac.numerator, down=frac.denominator)

    window_size = int(window_sec * target_sr)
    windows = window_signal(raw_signal, window_size, overlap)

    spectrograms = []
    for w in windows:
        denoised_w = apply_vmd_to_window(w)
        spec = get_spectrogram(denoised_w, sr=target_sr)
        spectrograms.append(spec)

    return spectrograms


def preprocess_mems_field(filepath, source_sr=3000, target_sr=800,
                          window_sec=1.0, overlap=0.5):
    """
    Read a field MEMS accelerometer xlsx file, skip packet-loss gaps and
    downsample every continuous block from source_sr to target_sr, then window it.

    Source of the MEMS sampling rate (3000 Hz):
        Tariq et al., Water Practice & Technology, Vol 20 No 9, 2025.

    Returns: list of 1D numpy arrays (one per valid window)
    """
    import pandas as pd
    from fractions import Fraction
    from scipy.signal import resample_poly

    df = pd.read_excel(filepath)
    mask = pd.to_numeric(df.iloc[:, 0], errors='coerce').notna()
    df = df[mask].copy()
    dp = pd.to_numeric(df.iloc[:, 0]).values
    vals = pd.to_numeric(df.iloc[:, 1], errors='coerce').values

    # find continuous blocks: points with diff > 1 are block boundaries
    breaks = np.where(np.diff(dp) > 1)[0] + 1
    starts = np.concatenate([[0], breaks])
    ends = np.concatenate([breaks, [len(dp)]])

    frac = Fraction(target_sr, source_sr)  # 800/3000 → 4/15
    window_size = int(window_sec * target_sr)
    step = int(window_size * (1 - overlap))
    # minimum block length on the source side (at least one output window)
    min_source_pts = int(np.ceil(window_size * source_sr / target_sr))

    all_windows = []
    for s, e in zip(starts, ends):
        block = vals[s:e].astype(np.float64)
        if len(block) < min_source_pts:
            continue
        # NaN check: skip the block if all NaN, interpolate linearly if partly NaN
        if np.isnan(block).any():
            nans = np.isnan(block)
            if nans.all():
                continue
            idx = np.arange(len(block))
            block[nans] = np.interp(idx[nans], idx[~nans], block[~nans])
        downsampled = resample_poly(block, up=frac.numerator, down=frac.denominator)
        for i in range(0, len(downsampled) - window_size + 1, step):
            all_windows.append(downsampled[i:i + window_size])

    return all_windows
