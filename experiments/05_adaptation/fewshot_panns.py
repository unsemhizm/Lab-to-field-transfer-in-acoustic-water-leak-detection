"""Section 4.4, Table D3: PANNs few-label strategies on the 8092 Hz subset, every site combination (CPU, scikit-learn).

Designs: 1+1 (24 splits), 1+2 (84), 2+2 (84), 2+4 (210). Strategies, all on frozen PANNs embeddings:
  S0 LAB              lab model only (C = 0.01, balanced)
  S1 FIELD            field-only logistic regression on the training sites
  S2 JOINT w          lab rows added with total weight w x field weight (w = 0.1, 0.3, 1.0)
  S4 LR-PRIOR lambda  field fit anchored to the lab weights (Eq. 1; lambda = 0.1, 1.0)
  S5 STACK            field model with the lab model's score as an extra input
  S6 LAB+CAL          lab model + Platt-like recalibration on the log of its score (field labels only)
The lab model does not depend on the split and is fitted once (the original script refitted the same
deterministic model in every split).
Outputs: fewshot_panns_splits.csv (one row per split and strategy), fewshot_panns_summary.csv
Runtime: ~10 min (CPU).
"""
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from lab2field import caches, splits
from lab2field.paths import result_path
from lab2field.runtime import SEED

DESIGNS = (("1+1", 1, 1), ("1+2", 1, 2), ("2+2", 2, 2), ("2+4", 2, 4))


def lr_prior(Xs, y, weights, w_lab, b_lab, lam):
    """Eq. 1 with scipy L-BFGS-B (float64); weights normalised to sum to one."""
    a = weights / weights.sum()

    def objective(theta):
        w, b = theta[:-1], theta[-1]
        z = Xs @ w + b
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        disp = w - w_lab
        return (float(np.sum(a * (np.logaddexp(0, z) - y * z)) + 0.5 * lam * disp @ disp),
                np.append(Xs.T @ (a * (p - y)) + lam * disp, np.sum(a * (p - y))))

    res = minimize(objective, np.append(w_lab, b_lab), jac=True, method="L-BFGS-B", options={"maxiter": 500})
    return res.x[:-1], float(res.x[-1])


def field_model(X_fit, y_fit, w_fit, X_pred):
    s = StandardScaler().fit(X_fit)
    m = LogisticRegression(C=0.01, max_iter=3000, random_state=SEED).fit(np.nan_to_num(s.transform(X_fit)), y_fit, sample_weight=w_fit)
    return m.predict_proba(np.nan_to_num(s.transform(X_pred)))[:, 1]


def main():
    win = caches.load_windows()
    m_lab = win.mask(domain="lab", kind="clean", split="train")
    lab_x, lab_y = caches.load_panns()[m_lab].astype(np.float64), win.meta.y.to_numpy(dtype=int)[m_lab]
    X, _, y, site, sr = caches.load_field_bank().clean("panns")
    m8 = sr == 8092
    X, y, site = X[m8].astype(np.float64), y[m8], site[m8]
    label = {s: int(y[site == s][0]) for s in sorted(set(site))}
    pos, neg = [s for s in label if label[s] == 1], [s for s in label if label[s] == 0]

    lab_scaler = StandardScaler().fit(lab_x)
    lab_w = compute_sample_weight("balanced", lab_y)
    lab_model = LogisticRegression(C=0.01, max_iter=5000, random_state=SEED).fit(np.nan_to_num(lab_scaler.transform(lab_x)), lab_y, sample_weight=lab_w)
    w_lab, b_lab = lab_model.coef_[0], float(lab_model.intercept_[0])
    lab_score = lambda A: lab_model.predict_proba(np.nan_to_num(lab_scaler.transform(A)))[:, 1]  # noqa: E731

    rows = []
    for name, kp, kn in DESIGNS:
        for split_id, (p_tr, n_tr) in enumerate(splits.few_label_splits(pos, neg, kp, kn), start=1):
            train = list(p_tr) + list(n_tr)
            test = [s for s in pos + neg if s not in train]
            tr, te = np.isin(site, train), np.isin(site, test)
            x_tr, y_tr, x_te = X[tr], np.array([label[s] for s in site[tr]]), X[te]
            w_f = compute_sample_weight("balanced", y_tr)
            s_te_lab, s_tr_lab = lab_score(x_te), lab_score(x_tr)
            pred = {"S0 LAB": s_te_lab, "S1 FIELD": field_model(x_tr, y_tr, w_f, x_te)}
            for w in (0.1, 0.3, 1.0):
                pred[f"S2 JOINT w={w:.1f}"] = field_model(np.vstack([x_tr, lab_x]), np.concatenate([y_tr, lab_y]),
                                                          np.concatenate([w_f, lab_w / lab_w.sum() * w_f.sum() * w]), x_te)
            pred["S5 STACK"] = field_model(np.column_stack([x_tr, s_tr_lab]), y_tr, w_f, np.column_stack([x_te, s_te_lab]))
            cal = LogisticRegression(C=1e6, random_state=SEED).fit(np.log(np.clip(s_tr_lab, 1e-6, 1 - 1e-6))[:, None], y_tr, sample_weight=w_f)
            pred["S6 LAB+CAL"] = cal.predict_proba(np.log(np.clip(s_te_lab, 1e-6, 1 - 1e-6))[:, None])[:, 1]
            xs_tr, xs_te = np.nan_to_num(lab_scaler.transform(x_tr)), np.nan_to_num(lab_scaler.transform(x_te))
            for lam in (0.1, 1.0):
                w, b = lr_prior(xs_tr, y_tr, w_f, w_lab, b_lab, lam)
                pred[f"S4 LR-PRIOR l={lam:.1f}"] = 1 / (1 + np.exp(-np.clip(xs_te @ w + b, -30, 30)))
            y_te = np.array([label[s] for s in test])
            held = next(s for s in test if label[s] == 1)
            for strategy, p in pred.items():
                sc = np.array([p[site[te] == s].mean() for s in test])
                rows.append(dict(design=name, split_id=split_id, heldout_positive_site=held, train_sites=";".join(train),
                                 test_sites=";".join(test), strategy=f"PANNs {strategy}", scores=json.dumps(sc.tolist()),
                                 auc=roc_auc_score(y_te, sc), accuracy_at_0_5=float(np.mean((sc >= 0.5) == y_te))))
        print(f"  {name} done", flush=True)
    raw = pd.DataFrame(rows)
    raw.to_csv(result_path("fewshot_panns_splits.csv"), index=False)
    summary = raw.groupby(["design", "strategy"], sort=False).agg(
        n_splits=("auc", "count"), mean_auc=("auc", "mean"), sd_auc=("auc", "std"), median_auc=("auc", "median"),
        min_auc=("auc", "min"), max_auc=("auc", "max"), mean_accuracy_at_0_5=("accuracy_at_0_5", "mean")).reset_index()
    summary.round(4).to_csv(result_path("fewshot_panns_summary.csv"), index=False)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
