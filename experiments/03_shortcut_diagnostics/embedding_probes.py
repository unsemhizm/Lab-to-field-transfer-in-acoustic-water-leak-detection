"""Table 6: what do frozen PANNs embeddings of the field hydrophone windows encode?

Leave-one-site-out linear probes (balanced L2-LR, C = 0.1) on the 18 sites:
  leak (all sites) | device 4096 vs 8092 Hz (all sites) | device within leak sites |
  leak within the 8092 Hz sites (device held fixed)
Reference values: the device flag used as a leak score, the device AUC of the leak probe's scores, and
the device AUC a perfect leak classifier would reach (ceiling set by the class-device overlap).
Output: embedding_probes.csv
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, matthews_corrcoef, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from lab2field import caches
from lab2field.paths import result_path


def probe():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced"))


def loso_scores(X, target, groups):
    p = np.zeros(len(target))
    for tr, te in LeaveOneGroupOut().split(X, target, groups):
        p[te] = np.nan if len(set(target[tr])) < 2 else probe().fit(X[tr], target[tr]).predict_proba(X[te])[:, 1]
    return p


def report(name, p, target, groups):
    ok = ~np.isnan(p)
    s = pd.DataFrame({"g": groups[ok], "t": target[ok], "p": p[ok]}).groupby("g").agg(t=("t", "first"), p=("p", "mean"))
    return dict(probe=name, window_auc=roc_auc_score(target[ok], p[ok]), window_bal_acc=balanced_accuracy_score(target[ok], p[ok] > .5),
                site_auc=roc_auc_score(s.t, s.p), site_bal_acc=balanced_accuracy_score(s.t, s.p > .5), n_sites=len(s))


def main():
    win = caches.load_windows()
    m = win.mask(domain="hydro")
    X, M = caches.load_panns()[m], win.meta.loc[m].reset_index(drop=True)
    site, y, hw = M.group.to_numpy(), M.y.to_numpy(), (M.sr.to_numpy() == 8092).astype(int)
    S = pd.DataFrame({"site": site, "y": y, "hw": hw}).groupby("site").agg(y=("y", "max"), hw=("hw", "max")).reset_index()
    phi = matthews_corrcoef(S.y, S.hw)

    p_leak = loso_scores(X, y, site)
    rows = [report("leak (LOSO, 18 sites)", p_leak, y, site),
            report("device 4096 / 8092 Hz (LOSO, 18 sites)", loso_scores(X, hw, site), hw, site)]
    ml, m8 = y == 1, hw == 1
    rows.append(report("device within leak sites (LOSO, 10 sites)", loso_scores(X[ml], hw[ml], site[ml]), hw[ml], site[ml]))
    rows.append(report("leak within 8092 Hz sites (LOSO, 11 sites)", loso_scores(X[m8], y[m8], site[m8]), y[m8], site[m8]))
    rows.append(dict(probe="device flag used as leak score", window_auc=roc_auc_score(y, 1 - hw), site_auc=roc_auc_score(S.y, 1 - S.hw), n_sites=len(S)))
    rows.append(dict(probe="leak-probe scores -> device AUC", window_auc=roc_auc_score(hw, -p_leak), n_sites=18))
    rows.append(dict(probe="ceiling: perfect leak classifier -> device AUC", window_auc=roc_auc_score(hw, -y), n_sites=18))
    out = pd.DataFrame(rows).round(3)
    out["phi_class_device"] = round(phi, 3)
    out.to_csv(result_path("embedding_probes.csv"), index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
