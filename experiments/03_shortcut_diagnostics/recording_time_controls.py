"""Table 6 (recording time row), Figure 10a, Section 4.4: recording-time controls on the 8092 Hz subset, GPU.

A  time-of-day probe: inside the 8 no-leak 8092 Hz sites (no leak present), can PANNs embeddings tell
   night recordings (No-Leak_2.1-2.4, 03:30-04:30) from day/evening ones (2.5-2.8)? LOSO linear probe.
B  pure-night subset: 3 leak + 4 night no-leak sites, i.e. device and recording time held fixed.
   Compared on the full 8092 Hz subset and on the night subset:
     zero-shot lab model, lab model with channel augmentation (both C = 0.01),
     field-only night LOSO (C = 0.1), and LR-PRIOR with 1+1 (12 splits) and 2+2 (18 splits).
   Exact permutation p over all label arrangements (35 for 3 of 7 sites).

Output: recording_time_controls.csv
"""
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, roc_auc_score

from lab2field import caches, data, linear, metrics, splits
from lab2field.paths import result_path
from lab2field.runtime import SEED, require_cuda, seed_everything

DEV = require_cuda()
NIGHT = set(data.NIGHT_8092_SITES)


def t(x):
    return torch.as_tensor(x, dtype=torch.float32, device=DEV)


def loso_linear(X, y, units, C=0.1):
    """Leave-one-unit-out balanced linear probe; returns window scores."""
    p = np.zeros(len(y), dtype=float)
    for held in sorted(set(units)):
        tr, te = units != held, units == held
        p[te], *_ = linear.fit_predict_standardized(t(X[tr]), t(y[tr]), t(X[te]), C=C)
    return p


def unit_row(subset, method, y_win, p_win, units, notes=""):
    u = metrics.unit_scores(p_win, y_win, units)
    lo, hi = metrics.bootstrap_ci(u.y, u.score)
    p, n_perm = metrics.exact_permutation_p(u.y, u.score)
    return dict(subset=subset, method=method, n_sites=len(u), site_auc=metrics.auc(u.y, u.score),
                window_auc=metrics.auc(y_win, p_win), ci95_lo=lo, ci95_hi=hi, exact_perm_p=p,
                notes=notes or f"{n_perm} label arrangements")


def main():
    seed_everything(SEED)
    X, _, y, site, sr = caches.load_field_bank().clean("panns")
    rows = []

    # A: time-of-day probe inside the no-leak 8092 Hz sites
    m = (sr == 8092) & (y == 0)
    tod = np.array([0 if s in NIGHT else 1 for s in site[m]])
    p = loso_linear(X[m], tod, site[m])
    rows.append(unit_row("no-leak 8092 Hz sites: night (4) vs day/evening (4)", "PANNs time-of-day probe (LOSO, C=0.1)",
                         tod, p, site[m], notes="can recording time be read without any leak present?"))

    # B: zero-shot models on the full and night-matched 8092 Hz subsets
    win = caches.load_windows()
    E, E_aug = caches.load_panns(), caches.load_channel_copies()
    lab_clean, lab_tr = win.mask(domain="lab", kind="clean"), win.mask(domain="lab", kind="clean", split="train")
    field = win.mask(domain="hydro", kind="clean")
    fm = win.meta.loc[field].reset_index(drop=True)
    y_lab = win.meta.y.to_numpy(dtype=np.float32)[lab_tr]
    fits = {"zero-shot lab model": (E[lab_tr], y_lab),
            "lab model + channel augmentation": (np.concatenate([E[lab_tr], *E_aug[:, lab_tr[lab_clean], :]]),
                                                 np.tile(y_lab, 1 + E_aug.shape[0]))}
    for name, (Xf, yf) in fits.items():
        mu, sd = linear.standardize_fit(t(Xf))
        w, b = linear.fit_logistic((t(Xf) - mu) / sd, t(yf), C=0.01)
        pf = linear.predict_logistic((t(E[field]) - mu) / sd, w, b)
        for subset, keep in (("8092 Hz, all 11 sites", (fm.sr == 8092).to_numpy()),
                             ("8092 Hz, night only (7 sites)", fm.group.isin(NIGHT).to_numpy())):
            rows.append(unit_row(subset, name, fm.y.to_numpy()[keep], pf[keep], fm.group.to_numpy()[keep]))

    # B: field-only LOSO and LR-PRIOR inside the night subset
    n = np.isin(site, list(NIGHT))
    Xn, sn, yn = X[n], site[n], y[n]
    rows.append(unit_row("8092 Hz, night only (7 sites)", "field-only night LOSO (PANNs + LR, C=0.1)", yn,
                         loso_linear(Xn, yn, sn), sn))
    mu_l, sd_l = linear.standardize_fit(t(E[lab_tr]))
    w_l, b_l = linear.fit_logistic((t(E[lab_tr]) - mu_l) / sd_l, t(y_lab), C=0.01)
    Xn_l = (t(Xn) - mu_l) / sd_l
    pos = ["Leak_3.1", "Leak_3.2", "Leak_3.3"]
    neg = ["No-Leak_2.1", "No-Leak_2.2", "No-Leak_2.3", "No-Leak_2.4"]
    for kp, kn in ((1, 1), (2, 2)):
        aucs, accs = [], []
        for p_tr, n_tr in splits.few_label_splits(pos, neg, kp, kn):
            itr = np.isin(sn, list(set(p_tr) | set(n_tr)))
            w, b = linear.fit_logistic(Xn_l[itr], t(yn[itr]), prior=(w_l, b_l, 0.1))
            u = metrics.unit_scores(linear.predict_logistic(Xn_l[~itr], w, b), yn[~itr], sn[~itr])
            aucs.append(roc_auc_score(u.y, u.score))
            accs.append(accuracy_score(u.y, (u.score >= 0.5).astype(int)))
        rows.append(dict(subset="8092 Hz, night only (7 sites)", method=f"LR-PRIOR {kp}+{kn} (lambda=0.1, {len(aucs)} splits)",
                         n_sites=7, site_auc=np.mean(aucs), window_auc=np.nan, ci95_lo=np.min(aucs), ci95_hi=np.max(aucs),
                         exact_perm_p=np.nan, notes=f"median AUC {np.median(aucs):.3f}; accuracy at 0.5 {np.mean(accs):.3f}; "
                                                    "ci95 columns hold min / max over splits"))
    out = pd.DataFrame(rows).round(4)
    out.to_csv(result_path("recording_time_controls.csv"), index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
