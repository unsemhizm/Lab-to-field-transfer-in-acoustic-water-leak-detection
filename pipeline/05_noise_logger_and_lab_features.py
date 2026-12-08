"""Step 5: noise-logger PANNs embeddings and lab hand-crafted features.

  cache/noise_logger_panns.npz  PANNs of every 2 s window (1 s hop) of the 56 noise-logger WAVs at 4096 Hz
                                (30 stations); a file shorter than one window is zero-padded to one window.
  cache/lab_hand.npz            78 hand-crafted features of every 1 s lab hydrophone window (train and val),
                                used by the joint lab+field configurations of the nested LOSO.

Runtime: ~2 min GPU + ~5 min CPU.
"""
import numpy as np
from joblib import Parallel, delayed

from lab2field import data, dsp, features
from lab2field.paths import cache_path
from lab2field.runtime import require_cuda, timed

WIN, HOP = 2 * dsp.SR, dsp.SR


def windows_with_padding(x):
    ws = dsp.sliding_windows(x, WIN, HOP)
    if not ws:
        pad = np.zeros(WIN)
        pad[:len(x)] = x
        ws = [pad]
    return ws


def lab_job(rec):
    return features.hand_feature_windows(dsp.read_lab_raw(rec.path)), rec.label, rec.split, rec.exp


def main():
    require_cuda()
    with timed("noise-logger PANNs"):
        W, y, g = [], [], []
        for f, label, station, _ in data.noise_logger_files():
            x, _ = dsp.read_wav(f)
            for w in windows_with_padding(dsp.bandpass(x)):
                W.append(dsp.rms_normalize(w).astype(np.float32))
                y.append(label)
                g.append(station)
        E = features.PannsEmbedder().embed(W)
        np.savez(cache_path("noise_logger_panns.npz"), E=E.astype(np.float32), y=np.array(y, dtype=np.int8), group=np.array(g))
        print(f"{len(W)} windows, {len(set(g))} stations")

    with timed("lab hand-crafted features"):
        res = Parallel(n_jobs=-1)(delayed(lab_job)(r) for r in data.lab_recordings())
        np.savez(cache_path("lab_hand.npz"),
                 X=np.concatenate([r[0] for r in res]),
                 y=np.concatenate([[r[1]] * len(r[0]) for r in res]),
                 split=np.concatenate([[r[2]] * len(r[0]) for r in res]),
                 exp=np.concatenate([[r[3]] * len(r[0]) for r in res]))


if __name__ == "__main__":
    main()
