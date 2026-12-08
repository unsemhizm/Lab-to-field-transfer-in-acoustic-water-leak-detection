"""Figure 10b, Section 4.4: field-only training with nested LOSO model selection on the 18 hydrophone sites (CPU).

For every outer test site, one of 24 candidate configurations is chosen by an inner LOSO on the other
17 sites only; the outer site never influences the choice. Candidate grid (fixed in advance):
  features  INV (XGBoost) | PANNs (LR) | FUSION (mean of the two site scores)
  training  all training sites | 8092 Hz training sites only
  augment   none | all five per-recording augmentations + mixup (seed 0)
  lab rows  none | lab_w = 0.1
Inner criterion: AUC over the inner held-out 8092 Hz sites, ties broken by the separation gap
(min leak score - max no-leak score), then by list order.
Outputs: nested_loso_sites.csv (outer score and chosen configuration per site), nested_loso_summary.csv
Runtime: ~1-2 h on all CPU cores (XGBoost and scikit-learn; small models, many fits).
"""
import itertools
from collections import Counter

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

from lab2field import field_loso as FL
from lab2field.paths import result_path

AUG_ALL = dict(augs=list(FL.AUG_TYPES), mixup=True)
CANDIDATES = [(f"{feat}|{train}|{an}|lab{lab:.1f}", dict(feat=feat, train=train, lab_w=lab, **aug))
              for feat, train, (an, aug), lab in itertools.product(
                  ["INV", "PANNs", "FUSION"], ["ALL", "ONLY8092"], [("none", {}), ("augALL", AUG_ALL)], [0.0, 0.1])]


def training_sites(cand, pool):
    _, _, is8 = FL.field_data().sites()
    return [s for s in pool if is8[s]] if cand["train"] == "ONLY8092" else list(pool)


def inner(ci, outer):
    names, y, is8 = FL.field_data().sites()
    cand = CANDIDATES[ci][1]
    pool = [s for s in names if s != outer]
    tests = [s for s in pool if is8[s]]
    sc = np.array([FL.fold_score(cand, training_sites(cand, [t for t in pool if t != s]), s, 0) for s in tests])
    yy = np.array([y[s] for s in tests])
    return roc_auc_score(yy, sc), sc[yy == 1].min() - sc[yy == 0].max()


def outer_score(outer, ci):
    names, _, _ = FL.field_data().sites()
    cand = CANDIDATES[ci][1]
    return FL.fold_score(cand, training_sites(cand, [s for s in names if s != outer]), outer, 0)


def main():
    names, y, _ = FL.field_data().sites()
    jobs = [(ci, o) for o in names for ci in range(len(CANDIDATES))]
    res = Parallel(n_jobs=-1)(delayed(inner)(ci, o) for ci, o in jobs)
    best = {}
    for (ci, o), (auc, gap) in zip(jobs, res):
        best.setdefault(o, []).append((auc, gap, -ci))
    chosen = {o: -max(v)[2] for o, v in best.items()}
    scores = dict(zip(names, Parallel(n_jobs=-1)(delayed(outer_score)(o, chosen[o]) for o in names)))

    pd.DataFrame([dict(site=o, chosen=CANDIDATES[chosen[o]][0], score=scores[o], y=y[o]) for o in names]).to_csv(
        result_path("nested_loso_sites.csv"), index=False)
    summary = FL.site_metrics(scores)
    pd.DataFrame([summary]).to_csv(result_path("nested_loso_summary.csv"), index=False)
    print("selection frequency:", Counter(CANDIDATES[chosen[o]][0] for o in names).most_common())
    print({k: round(float(v), 3) for k, v in summary.items()})


if __name__ == "__main__":
    main()
