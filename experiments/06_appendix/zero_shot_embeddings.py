"""Appendix C: zero-shot lab -> field with frozen PANNs and AST, 16 configurations.

Lab training windows only (clean, optionally plus background-augmented copies) train a linear probe
(C = 0.01, balanced) or XGBoost on the embedding or on the log AudioSet class scores; nothing is
fitted on field data. Reported per configuration: lab validation window AUC, site AUC on the 18
hydrophone sites, within-8092 Hz site AUC with exact permutation p, recording AUC within 8092 Hz,
noise-logger station AUC and mean site scores per hydrophone group.
Requires cache/ast.npz (pipeline/02_embeddings.py --ast).
Outputs: zero_shot_embeddings.csv, zero_shot_embeddings_sites.csv
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from lab2field import caches, metrics
from lab2field.paths import cache_path, result_path
from lab2field.runtime import SEED


def evaluate(p, M, hydro, nl, val):
    y = M.y.to_numpy()
    h = metrics.unit_scores(p[hydro], y[hydro], M.group.to_numpy()[hydro])
    m8 = h.unit.str.contains("Leak_3|No-Leak_2").to_numpy()
    r = metrics.unit_scores(p[hydro], y[hydro], M.rec.to_numpy()[hydro], extra={"sr": M.sr.to_numpy()[hydro]})
    n = metrics.unit_scores(p[nl], y[nl], M.group.to_numpy()[nl])
    pick = lambda key: h.score[h.unit.str.contains(key)].mean()  # noqa: E731
    return dict(lab_val_window_auc=metrics.auc(y[val], p[val]), site_auc=metrics.auc(h.y, h.score),
                auc_8092=metrics.auc(h.y[m8], h.score[m8]), p_8092=metrics.exact_permutation_p(h.y[m8], h.score[m8])[0],
                recording_auc_8092=metrics.auc(r.y[r.sr != 4096], r.score[r.sr != 4096]), noise_logger_auc=metrics.auc(n.y, n.score),
                mean_leak_1=pick("Leak_1"), mean_leak_3=pick("Leak_3"), mean_noleak_2=pick("No-Leak_2")), dict(zip(h.unit, h.score))


def main():
    win = caches.load_windows()
    M = win.meta
    tr_clean, tr_aug = win.mask(domain="lab", split="train", kind="clean"), win.mask(domain="lab", split="train", kind="aug")
    val, hydro, nl = win.mask(domain="lab", split="val"), win.mask(domain="hydro"), win.mask(domain="nl")
    emb = {"PANNs": np.load(cache_path("panns.npz")), "AST": np.load(cache_path("ast.npz"))}
    y = M.y.to_numpy()
    rows, sites = [], {}
    for model in ("PANNs", "AST"):
        for feat in ("emb", "logit"):
            X = emb[model]["E"] if feat == "emb" else np.log(np.clip(emb[model]["L"], 1e-6, 1))
            for aug in (False, True):
                tr = tr_clean | (tr_aug if aug else False)
                Xs = np.nan_to_num(StandardScaler().fit(X[tr]).transform(X))
                w = compute_sample_weight("balanced", y[tr])
                for clf in ("LR", "XGB"):
                    if clf == "LR":
                        m = LogisticRegression(C=0.01, max_iter=5000).fit(Xs[tr], y[tr], sample_weight=w)
                    else:
                        m = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.5,
                                          random_state=SEED, verbosity=0, n_jobs=-1).fit(Xs[tr], y[tr], sample_weight=w)
                    name = f"{model} {feat} {'AUG' if aug else '---'} {clf}"
                    res, per_site = evaluate(m.predict_proba(Xs)[:, 1], M, hydro, nl, val)
                    rows.append(dict(config=name, model=model, features=feat, lab_augmentation=aug, classifier=clf, **res))
                    sites[name] = per_site
                    print(f"  {name}: 8092 AUC {res['auc_8092']:.3f}", flush=True)
    pd.DataFrame(rows).round(4).to_csv(result_path("zero_shot_embeddings.csv"), index=False)
    pd.DataFrame(sites).to_csv(result_path("zero_shot_embeddings_sites.csv"))


if __name__ == "__main__":
    main()
