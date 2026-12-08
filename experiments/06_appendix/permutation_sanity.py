"""Section 3.6: label-permutation check of the field LOSO pipeline (detects leakage in the code, not in the data).

The 18 site labels are shuffled 20 times (numpy default_rng(0)); for each shuffle the whole LOSO pipeline
is re-run with INV + XGBoost and with PANNs + LR. If no information leaks from the test site into
training, the mean AUC stays near 0.5.
Output: permutation_sanity.csv (one row per feature set and permutation)
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from lab2field import field_loso as FL
from lab2field.paths import result_path

warnings.filterwarnings("ignore")


def run(feat, n_perm=20):
    D = FL.field_data()
    original = D.rec_y.copy()
    names = sorted(set(D.rec_site))
    true = {s: int(original[D.rec_site == s][0]) for s in names}
    rng = np.random.default_rng(0)
    rows = []
    for i in range(n_perm):
        perm = dict(zip(names, rng.permutation([true[s] for s in names])))
        D.rec_y = np.array([perm[s] for s in D.rec_site])
        sc = [FL.fold_score(dict(feat=feat, scope="ALL"), [t for t in names if t != s], s, 0) for s in names]
        rows.append(dict(feature=feat, permutation=i, n_sites=len(names), site_auc=roc_auc_score([perm[s] for s in names], sc)))
    D.rec_y = original
    return rows


def main():
    out = pd.DataFrame(run("INV") + run("PANNs"))
    out.to_csv(result_path("permutation_sanity.csv"), index=False)
    print(out.groupby("feature").site_auc.agg(["mean", "std", "min", "max"]).round(3).to_string())


if __name__ == "__main__":
    main()
