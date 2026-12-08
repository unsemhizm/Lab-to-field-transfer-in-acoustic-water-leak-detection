"""Figure 7, Section 4.3, Table D1: the split ladder, GPU.

The same data and classifiers are evaluated under four splits that remove, step by step, what training
and test share:
  1 overlapping windows    5-fold over 50 %-overlapping windows (neighbouring windows share samples)
  2 disjoint windows       5-fold over every second window (no shared samples, same recordings)
  3 whole recordings       5-fold StratifiedGroupKFold over WAV files (same station, other files)
  4 station / site LOSO    leave one station or site out (nothing shared but the device type)
Rungs 1-2 are scored per window, 3 per recording, 4 per station/site.

Data sets: 30 noise-logger stations (4096 Hz) with PANNs, F68 and INV (GPU features, 1 s windows), and
the 11 hydrophone sites at 8092 Hz with PANNs and F68. Classifiers: balanced L2 logistic regression
(L-BFGS), a two-layer MLP and GPU XGBoost.

Output: split_ladder.csv
Runtime: ~15 min on an RTX 4050.
"""
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from lab2field import caches, data, features, linear, splits
from lab2field.models import ladder_mlp
from lab2field.paths import result_path
from lab2field.runtime import SEED, require_cuda, seed_everything

DEV = require_cuda()


# --------------------------------------------------------------------------- classifiers
def _standardize(X_tr, X_te):
    a, b = torch.as_tensor(X_tr, dtype=torch.float32, device=DEV), torch.as_tensor(X_te, dtype=torch.float32, device=DEV)
    mu, sd = linear.standardize_fit(a)
    return (a - mu) / sd, (b - mu) / sd


def fit_mlp(X_tr, y_tr, X_te):
    torch.manual_seed(SEED)
    Xtr, Xte = _standardize(X_tr, X_te)
    ytr = torch.as_tensor(y_tr, dtype=torch.float32, device=DEV)
    n1 = ytr.sum().clamp_min(1.0)
    net = ladder_mlp(Xtr.shape[1]).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
    crit = nn.BCEWithLogitsLoss(pos_weight=((len(ytr) - n1).clamp_min(1.0) / n1).to(DEV))
    net.train()
    for _ in range(80):                       # full-batch steps
        opt.zero_grad()
        crit(net(Xtr).squeeze(1), ytr).backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        return torch.sigmoid(net(Xte).squeeze(1)).cpu().numpy()


def fit_xgb(X_tr, y_tr, X_te):
    Xtr, Xte = _standardize(X_tr, X_te)
    clf = XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                        tree_method="hist", device="cuda", random_state=SEED, eval_metric="logloss", verbosity=0)
    clf.fit(Xtr.cpu().numpy(), y_tr, sample_weight=compute_sample_weight("balanced", y_tr))
    return clf.predict_proba(Xte.cpu().numpy())[:, 1]


CLASSIFIERS = {
    "LR": lambda a, b, c: linear.fit_logistic_lbfgs(a, b, c, C=0.1, device=DEV, seed=SEED),
    "MLP": fit_mlp,
    "XGB": fit_xgb,
}


# --------------------------------------------------------------------------- ladder
def ladder(dataset, feats, X, y, rec, unit, disjoint, classifiers):
    rows = []
    for name in classifiers:
        fit = CLASSIFIERS[name]
        p1 = np.zeros(len(y))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y):
            p1[te] = fit(X[tr], y[tr], X[te])
        Xd, yd = X[disjoint], y[disjoint]
        p2 = np.zeros(len(yd))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xd, yd):
            p2[te] = fit(Xd[tr], yd[tr], Xd[te])
        p3 = np.zeros(len(y))
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X, y, groups=rec):
            p3[te] = fit(X[tr], y[tr], X[te])
        p4 = np.zeros(len(y))
        for u in sorted(pd.unique(unit)):
            te = unit == u
            p4[te] = fit(X[~te], y[~te], X[te])
        r3 = pd.DataFrame({"g": rec, "y": y, "p": p3}).groupby("g").mean()
        r4 = pd.DataFrame({"g": unit, "y": y, "p": p4}).groupby("g").mean()
        rows.append(dict(dataset=dataset, features=feats, classifier=name, n_units=len(pd.unique(unit)),
                         n_recordings=len(pd.unique(rec)), n_windows=len(y), n_windows_disjoint=len(yd),
                         overlap_auc=roc_auc_score(y, p1), overlap_acc=accuracy_score(y, (p1 >= 0.5).astype(int)),
                         disjoint_auc=roc_auc_score(yd, p2), disjoint_acc=accuracy_score(yd, (p2 >= 0.5).astype(int)),
                         recording_auc=roc_auc_score(r3.y.astype(int), r3.p), recording_acc=accuracy_score(r3.y.astype(int), (r3.p >= 0.5).astype(int)),
                         loso_auc=roc_auc_score(r4.y.astype(int), r4.p), loso_acc=accuracy_score(r4.y.astype(int), (r4.p >= 0.5).astype(int))))
        print(f"  {dataset} | {feats} | {name} done", flush=True)
    return rows


def noise_logger_inputs():
    """PANNs rows (2 s windows) and 1 s windows for hand-crafted features, with recording ids."""
    E, y_p, unit_p = caches.load_noise_logger_panns()
    rec_p, w1, y_h, rec_h, unit_h = [], [], [], [], []
    for r_idx, (f, label, station, _) in enumerate(data.noise_logger_files()):
        x, _ = sf.read(str(f))
        x = (x[:, 0] if x.ndim > 1 else x).astype(np.float32)
        rec_p += [f"nl_rec_{r_idx:02d}"] * max(1, len(range(0, len(x) - 8192 + 1, 4096)))
        for st in range(0, len(x) - 4096 + 1, 2048):
            w1.append(x[st:st + 4096])
            y_h.append(label)
            rec_h.append(f"nl_rec_{r_idx:02d}")
            unit_h.append(station)
    assert len(rec_p) == len(E), "noise-logger cache and file listing disagree"
    rec_p, rec_h = np.array(rec_p), np.array(rec_h)
    H = features.extract78_gpu(np.stack(w1), DEV)
    return (E, y_p, rec_p, unit_p, splits.disjoint_window_mask(rec_p)), \
           (H, np.array(y_h), rec_h, np.array(unit_h), splits.disjoint_window_mask(rec_h))


def main():
    seed_everything(SEED)
    (E, yp, rp, up, dp), (H, yh, rh, uh, dh) = noise_logger_inputs()
    rows = []
    nl = "noise loggers 4096 Hz (30 stations)"
    rows += ladder(nl, "PANNs", E, yp, rp, up, dp, ["LR", "MLP", "XGB"])
    rows += ladder(nl, "F68", H[:, features.F68], yh, rh, uh, dh, ["LR", "MLP", "XGB"])
    rows += ladder(nl, "INV", H[:, features.INV], yh, rh, uh, dh, ["LR", "MLP", "XGB"])

    bank = caches.load_field_bank()
    hy = "hydrophones 8092 Hz (11 sites)"
    for kind, feats, clfs in (("panns", "PANNs", ["LR", "XGB"]), ("hand", "F68", ["XGB"])):
        X, rec, y, site, sr = bank.clean(kind)
        m = sr == 8092
        rec_id = np.array([f"hy_rec_{r:02d}" for r in rec])
        X = X if kind == "panns" else X[:, features.F68]
        rows += ladder(hy, feats, X[m], y[m], rec_id[m], site[m], splits.disjoint_window_mask(rec_id)[m], clfs)

    out = pd.DataFrame(rows).round(4)
    out.to_csv(result_path("split_ladder.csv"), index=False)
    print(out[["dataset", "features", "classifier", "overlap_auc", "disjoint_auc", "recording_auc", "loso_auc"]].to_string(index=False))


if __name__ == "__main__":
    main()
