"""Figure 5, Section 4.2: mean amplitude spectra of lab and field hydrophone groups (descriptive).

Each recording at its native rate (lab .raw at 8000 Hz) is mean-removed and RMS-normalised; its Welch
spectrum (Hann, 1 s segments, 50 % overlap) is averaged per group in dB and put on a 0-4000 Hz grid
(10 Hz steps; empty above each group's Nyquist frequency).
Groups: lab leak, lab no-leak (scenario recordings, background noise excluded), field Leak_1 (4096 Hz),
Leak_3 (8092 Hz), No-Leak_2 (8092 Hz).
Output: spectral_profiles.csv (long format: group, freq_hz, psd_db, n_files)
"""
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import welch

from lab2field import paths
from lab2field.paths import result_path

GRID = np.arange(0, 4001, 10.0)
FIELD_GROUP = {"1": "field Leak_1 (4096 Hz)", "3": "field Leak_3 (8092 Hz)", "2": "field No-Leak_2 (8092 Hz)"}


def psd_db(x, sr):
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean()
    x = x / (np.sqrt(np.mean(x ** 2)) + 1e-12)
    f, p = welch(x, fs=sr, window="hann", nperseg=int(sr), noverlap=int(sr) // 2)
    return f, 10 * np.log10(p + 1e-12)


def main():
    groups = {}
    lab = [f for f in paths.LAB_RAW.rglob("*.raw") if "Background" not in str(f)]
    if not lab:
        raise SystemExit(f"no lab .raw files under {paths.LAB_RAW}")
    for f in lab:
        x, _ = sf.read(str(f), channels=1, samplerate=8000, subtype="PCM_32", endian="LITTLE")
        key = "lab no-leak" if "No-leak" in f.parts else "lab leak"
        groups.setdefault(key, []).append(psd_db(x, 8000))
    for f in paths.HYDROPHONES.glob("*/*.wav"):
        x, sr = sf.read(str(f))
        groups.setdefault(FIELD_GROUP[f.name.split(".")[0]], []).append(psd_db(x[:, 0] if x.ndim > 1 else x, sr))
    rows = []
    for key, specs in groups.items():
        mean = np.nanmean(np.vstack([np.interp(GRID, f, p, right=np.nan) for f, p in specs]), axis=0)
        rows += [dict(group=key, freq_hz=fr, psd_db=v, n_files=len(specs)) for fr, v in zip(GRID, mean)]
    out = pd.DataFrame(rows)
    out.to_csv(result_path("spectral_profiles.csv"), index=False)
    print(out.groupby("group").n_files.first())


if __name__ == "__main__":
    main()
