"""Appendix B: does random channel augmentation also help for channel pairs outside its own filter family?

The augmentation pool contains 4th-order low-passes (600-1800 Hz) and high-passes (60-250 Hz).
  AB                 in family: 900 Hz low-pass / 120 Hz high-pass (reference)
  P2_lp400_bandstop  outside:   400 Hz low-pass / 500-900 Hz band-stop
  P3_tilt            outside:   1st-order 500 Hz low-pass / high-pass (gentle spectral tilt)
Baseline vs augmentation, rho in {1.0, 0.9, 0.7}, 10 seeds; paired Wilcoxon, Holm over all pairs and rhos.
Outputs: channel_out_of_family_runs.csv, channel_out_of_family_summary.csv, channel_out_of_family_tests.csv
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from lab2field import caches
from lab2field import channel_experiment as ce
from lab2field.paths import result_path

RHOS = [1.0, 0.9, 0.7]
PAIRS = ["AB", "P2_lp400_bandstop", "P3_tilt"]


def main():
    d = ce.lab_windows()
    copies = caches.load_channel_copies()
    rows = []
    for pair in PAIRS:
        EA, EB = caches.load_filter_pair(pair)
        for seed in ce.SEEDS:
            des = ce.design(d, seed, RHOS)
            tests = {k: ce.pick(a, EA, EB) for k, a in ce.test_assignments(d.y, des.neutral).items()}
            for rho in RHOS:
                X_tr = ce.pick(des.train_assign[rho], EA, EB)
                for method in ("baseline", "aug"):
                    P = {k: np.zeros(len(d.y)) for k in tests}
                    for f in range(ce.K_FOLDS):
                        tr, te = np.where(des.folds != f)[0], np.where(des.folds == f)[0]
                        X, Y = (ce.augmented(X_tr[tr], d.y[tr], copies, tr) if method == "aug" else (X_tr[tr], d.y[tr]))
                        clf = ce.probe().fit(X, Y)
                        for k, Xt in tests.items():
                            P[k][te] = clf.predict_proba(Xt[te])[:, 1]
                    rows.append(dict(pair=pair, rho=rho, seed=seed, method=method,
                                     **{f"auc_{k}": roc_auc_score(d.y, p) for k, p in P.items()}))
            print(f"  {pair} seed {seed} done", flush=True)
    runs = pd.DataFrame(rows)
    runs.to_csv(result_path("channel_out_of_family_runs.csv"), index=False)
    summary = runs.groupby(["pair", "rho", "method"], sort=False)[["auc_matched", "auc_swapped", "auc_neutral"]].agg(["mean", "std"]).round(3)
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.to_csv(result_path("channel_out_of_family_summary.csv"))
    tests = ce.paired_tests(runs, ["pair", "rho"])
    tests.round(4).to_csv(result_path("channel_out_of_family_tests.csv"), index=False)
    print(summary.to_string())
    print(tests.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
