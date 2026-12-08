"""Appendix D.4 (and the inputs of unit_level_cis.py): channel augmentation with an independent scikit-learn implementation.

Same design as unlabeled_methods.py (lab training split -> 18 hydrophone sites, PANNs, balanced L2-LR with
C = 0.01) but fitted with scikit-learn's L-BFGS instead of the GPU Newton solver. Field labels are used only
for the final metrics. The two implementations agree in direction but not in every digit (0.663 vs 0.638),
which is why the paper reports the GPU run in the main text and this one in Appendix D.
Outputs: channel_aug_sklearn_summary.csv, channel_aug_sklearn_sites.csv
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from lab2field import caches
from lab2field.paths import result_path


def main():
    win = caches.load_windows()
    E, copies = caches.load_panns(), caches.load_channel_copies()
    lab_clean, lab_tr = win.mask(domain="lab", kind="clean"), win.mask(domain="lab", kind="clean", split="train")
    field = win.mask(domain="hydro")
    fm = win.meta.loc[field].reset_index(drop=True)
    y_tr, X_tr, X_field = win.meta.y.to_numpy()[lab_tr], E[lab_tr], E[field]
    X_aug = copies[:, lab_tr[lab_clean], :]
    assert X_aug.shape[1:] == X_tr.shape, "channel-copy cache is misaligned with the lab windows"

    def fit_score(X, y):
        s = StandardScaler().fit(X)
        m = LogisticRegression(C=0.01, max_iter=5000).fit(s.transform(X), y, sample_weight=compute_sample_weight("balanced", y))
        return m.predict_proba(s.transform(X_field))[:, 1]

    preds = {"lab_only": fit_score(X_tr, y_tr),
             "lab_channel_aug": fit_score(np.concatenate([X_tr, *X_aug]), np.tile(y_tr, 1 + len(X_aug)))}
    rows, frames = [], []
    for name, p in preds.items():
        f = fm[["group", "y", "sr", "rec"]].assign(p_leak=p)
        s = f.groupby("group", sort=True).agg(y=("y", "first"), p_leak=("p_leak", "mean"), sr=("sr", "first"), n_windows=("y", "size"))
        in8 = s.sr == 8092
        rows.append(dict(model=name, n_sites=len(s), site_auc=roc_auc_score(s.y, s.p_leak), window_auc=roc_auc_score(f.y, f.p_leak),
                         site_auc_8092=roc_auc_score(s.y[in8], s.p_leak[in8]), device_auc=roc_auc_score(in8.astype(int), s.p_leak),
                         mean_p_leak_4096=s.p_leak[~in8].mean(), mean_p_leak_8092=s.p_leak[in8].mean()))
        frames.append(s.reset_index(names="site").assign(model=name))
    pd.DataFrame(rows).to_csv(result_path("channel_aug_sklearn_summary.csv"), index=False)
    pd.concat(frames, ignore_index=True).to_csv(result_path("channel_aug_sklearn_sites.csv"), index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
