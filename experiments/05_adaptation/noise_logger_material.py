"""Table D4, Figure 10c: noise-logger stations split by the producers' pipe-material folders, GPU.

For all 30 stations, metal pipes (21) and non-metal pipes (11), PANNs embeddings are scored with:
  zero-shot lab model | lab model + channel augmentation | lab model after unlabelled CORAL alignment
  whole-file split (5-fold StratifiedGroupKFold over WAV files, field PANNs + LR)
  station LOSO, field-only (C = 0.1) | station LOSO, LR-PRIOR (lambda = 0.1)
Two station codes occur in both material folders, so within a material stratum stations are keyed
by material + code. The non-metal stratum has only 2 no-leak stations; its AUC is not interpretable.

Output: noise_logger_material.csv
"""
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedGroupKFold

from lab2field import caches, data, linear, metrics
from lab2field.paths import result_path
from lab2field.runtime import SEED, require_cuda, seed_everything

DEV = require_cuda()


def t(x):
    return torch.as_tensor(x, dtype=torch.float32, device=DEV)


def window_layout():
    """Material and recording id of every cached noise-logger window (canonical file order)."""
    mat, rec = [], []
    for r_idx, (f, _, _, folder) in enumerate(data.noise_logger_files()):
        x, _ = sf.read(str(f))
        n = max(1, len(range(0, len(x) - 8192 + 1, 4096)))
        mat += ["NonMetal" if "NonMetal" in folder else "Metal"] * n
        rec += [f"nl_wav_{r_idx:02d}"] * n
    return np.array(mat), np.array(rec)


def row(stratum, method, y, p, units, notes=""):
    u = metrics.unit_scores(p, y, units)
    return dict(stratum=stratum, method=method, n_units=len(u), auc=metrics.auc(u.y, u.score),
                acc_05=accuracy_score(u.y, (u.score >= 0.5).astype(int)), notes=notes)


def main():
    seed_everything(SEED)
    win = caches.load_windows()
    E, E_aug = caches.load_panns(), caches.load_channel_copies()
    lab_clean, lab_tr = win.mask(domain="lab", kind="clean"), win.mask(domain="lab", kind="clean", split="train")
    X_lab, y_lab = E[lab_tr], win.meta.y.to_numpy(dtype=np.float32)[lab_tr]
    mu_l, sd_l = linear.standardize_fit(t(X_lab))
    w_l, b_l = linear.fit_logistic((t(X_lab) - mu_l) / sd_l, t(y_lab), C=0.01)
    X_aug = np.concatenate([X_lab, *E_aug[:, lab_tr[lab_clean], :]], axis=0)
    mu_a, sd_a = linear.standardize_fit(t(X_aug))
    w_a, b_a = linear.fit_logistic((t(X_aug) - mu_a) / sd_a, t(np.tile(y_lab, 1 + E_aug.shape[0])), C=0.01)

    E_nl, y_nl, station = caches.load_noise_logger_panns()
    mat, rec = window_layout()
    assert len(mat) == len(E_nl), "noise-logger cache and file listing disagree"
    zero_shot = {
        "zero-shot lab model": linear.predict_logistic((t(E_nl) - mu_l) / sd_l, w_l, b_l),
        "lab model + channel augmentation": linear.predict_logistic((t(E_nl) - mu_a) / sd_a, w_a, b_a),
        "lab model + unlabelled CORAL": linear.predict_logistic(
            (t(linear.coral_align(X_lab, E_nl, shrink=1e-2, device=DEV)) - mu_l) / sd_l, w_l, b_l),
    }

    rows = []
    for stratum, keep in (("all stations (56 files, 30 stations)", np.ones(len(E_nl), bool)),
                          ("metal pipes (30 files, 21 stations)", mat == "Metal"),
                          ("non-metal pipes (26 files, 11 stations; 2 no-leak)", mat == "NonMetal")):
        Em, ym, rm = E_nl[keep], y_nl[keep], rec[keep]
        gm = np.char.add(np.char.add(mat[keep], "_"), station[keep]) if not stratum.startswith("all") else station[keep]
        for name, p in zero_shot.items():
            rows.append(row(stratum, name, ym, p[keep], gm, notes=f"window AUC {metrics.auc(ym, p[keep]):.3f}"))

        p_file = np.zeros(len(ym))
        for tr, te in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(Em, ym, rm):
            p_file[te], *_ = linear.fit_predict_standardized(t(Em[tr]), t(ym[tr]), t(Em[te]), C=0.1)
        p_field, p_prior = np.zeros(len(ym)), np.zeros(len(ym))
        for held in sorted(set(gm)):
            tr, te = gm != held, gm == held
            p_field[te], *_ = linear.fit_predict_standardized(t(Em[tr]), t(ym[tr]), t(Em[te]), C=0.1)
            w, b = linear.fit_logistic((t(Em[tr]) - mu_l) / sd_l, t(ym[tr]), prior=(w_l, b_l, 0.1))
            p_prior[te] = linear.predict_logistic((t(Em[te]) - mu_l) / sd_l, w, b)
        rows.append(row(stratum, "whole-file split (5-fold, field PANNs + LR)", ym, p_file, rm,
                        notes="files of one station can fall in training and test"))
        rows.append(row(stratum, "station LOSO, field-only", ym, p_field, gm))
        rows.append(row(stratum, "station LOSO, LR-PRIOR (lambda=0.1)", ym, p_prior, gm))
    out = pd.DataFrame(rows).round(4)
    out.to_csv(result_path("noise_logger_material.csv"), index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
