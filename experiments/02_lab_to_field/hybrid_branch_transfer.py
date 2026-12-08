"""Table 5 (HybridLeakDetector row): hydrophone branch of the project's hybrid model on the 18 field sites.

The frozen 128-d CNN-branch features of the lab training windows train an XGBoost head (settings of
the original field test, run_14); the head scores the field hydrophone windows. Inputs are written by
legacy/hybrid/run14_hybrid_field_test.py (features_14_lab.npz, features_14_hydro.npz). If that step could not
run (it needs data/processed/), the feature files saved for the paper in results/reference/ are used instead
and the output says so in the column `input_source`.

Outputs: hybrid_branch_sites.csv (per site), hybrid_branch_summary.csv (AUC with CI, 0.5-threshold metrics)
"""
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from lab2field import metrics
from lab2field.paths import REFERENCE_DIR, RESULTS_DIR, result_path

XGB = dict(n_estimators=500, max_depth=6, learning_rate=0.01, subsample=0.8, colsample_bytree=0.8,
           random_state=42, eval_metric="logloss", verbosity=0)


def main():
    src = RESULTS_DIR / "legacy"
    source = "fresh run (results/runs/legacy)"
    if not (src / "features_14_lab.npz").exists():
        src, source = REFERENCE_DIR, "REFERENCE features (legacy step not run)"
        print("NOTE: legacy HybridLeakDetector features not found in this run; using results/reference/features_14_*.npz")
    lab = np.load(src / "features_14_lab.npz")
    field = np.load(src / "features_14_hydro.npz", allow_pickle=True)
    X, y = lab["X_tr_cnn"], lab["y_train"].astype(int)
    clf = XGBClassifier(**XGB, scale_pos_weight=(y == 0).sum() / (y == 1).sum()).fit(X, y)
    p = clf.predict_proba(field["X"])[:, 1]
    yw = field["y"].astype(int)
    sites = metrics.unit_scores(p, yw, field["groups"].astype(str))
    sites.to_csv(result_path("hybrid_branch_sites.csv"), index=False)

    lo, hi = metrics.bootstrap_ci(sites.y, sites.score)
    s, ys = sites.score.to_numpy(), sites.y.to_numpy()
    out = pd.DataFrame([dict(model="HybridLeakDetector hydrophone branch + XGBoost", n_sites=len(sites),
                             window_auc=metrics.auc(yw, p), site_auc=metrics.auc(ys, s), ci95_lo=lo, ci95_hi=hi,
                             **metrics.threshold_metrics(ys, s), mean_score_leak=s[ys == 1].mean(),
                             mean_score_noleak=s[ys == 0].mean())]).round(4).assign(input_source=source)
    out.to_csv(result_path("hybrid_branch_summary.csv"), index=False)
    print(out.T.to_string())


if __name__ == "__main__":
    main()
