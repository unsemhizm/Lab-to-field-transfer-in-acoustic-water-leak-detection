"""Appendix C (Table C2): which frequency bands and which time structure does the zero-shot PANNs model use? GPU.

The lab model (PANNs + LR, C = 0.01, lab training split) is frozen; only the field hydrophone windows are
changed and re-embedded: one band removed (band-stop), only one band kept (band-pass), 0.25 s blocks
shuffled, time reversed. Bands: 50-150, 150-300, 300-600, 600-1000, 1000-1500, 1500-1946 Hz.
Output: frequency_ablation.csv (within-8092 site AUC with exact p, mean site score per group)
"""
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from lab2field import caches, dsp, metrics
from lab2field.features import PannsEmbedder
from lab2field.paths import result_path
from lab2field.runtime import SEED, require_cuda

BANDS = [(50, 150), (150, 300), (300, 600), (600, 1000), (1000, 1500), (1500, 1946)]


def main():
    require_cuda()
    win = caches.load_windows()
    E, M = caches.load_panns(), win.meta
    tr, h = win.mask(domain="lab", split="train", kind="clean"), win.mask(domain="hydro")
    scaler = StandardScaler().fit(E[tr])
    clf = LogisticRegression(C=0.01, max_iter=5000).fit(scaler.transform(E[tr]), M.y.to_numpy()[tr],
                                                        sample_weight=compute_sample_weight("balanced", M.y.to_numpy()[tr]))
    emb = PannsEmbedder()
    yh, gh = M.y.to_numpy()[h], M.group.to_numpy()[h]

    def score(ws, test):
        u = metrics.unit_scores(clf.predict_proba(scaler.transform(emb.embed(ws)))[:, 1], yh, gh)
        m8 = u.unit.str.contains("Leak_3|No-Leak_2").to_numpy()
        mean = lambda k: u.score[u.unit.str.contains(k)].mean()  # noqa: E731
        return dict(test=test, auc_8092=metrics.auc(u.y[m8], u.score[m8]), p_8092=metrics.exact_permutation_p(u.y[m8], u.score[m8])[0],
                    mean_leak_1=mean("Leak_1"), mean_leak_3=mean("Leak_3"), mean_noleak_2=mean("No-Leak_2"))

    def filt(ws, lo, hi, kind):
        nyq = dsp.SR / 2
        sos = butter(4, [lo / nyq, min(hi, nyq * 0.95) / nyq], btype=kind, output="sos")
        return [dsp.rms_normalize(sosfiltfilt(sos, w.astype(np.float64))).astype(np.float32) for w in ws]

    rng = np.random.default_rng(SEED)
    Wh = list(win.W[h])
    rows = [score(Wh, "baseline (unchanged)")]
    rows += [score(filt(Wh, lo, hi, "bandstop"), f"remove {lo}-{hi} Hz") for lo, hi in BANDS]
    rows += [score(filt(Wh, lo, hi, "bandpass"), f"keep {lo}-{hi} Hz") for lo, hi in BANDS]
    shuffled = []
    for w in Wh:
        b = np.array_split(w, 8)
        shuffled.append(np.concatenate([b[i] for i in rng.permutation(8)]).astype(np.float32))
    rows.append(score(shuffled, "shuffle 8 x 0.25 s blocks"))
    rows.append(score([w[::-1].copy() for w in Wh], "time reversed"))
    out = pd.DataFrame(rows).round(4)
    out.to_csv(result_path("frequency_ablation.csv"), index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
