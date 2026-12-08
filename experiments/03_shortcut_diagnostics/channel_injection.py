"""Figure 6b, Appendix B: does a classifier learn a channel that is correlated with the class? (lab data only)

Channel pair AB (900 Hz low-pass vs 120 Hz high-pass); class-channel agreement rho in {1.0, 0.9, 0.7, 0.5};
10 random designs per rho; 5-fold split by lab scenario. See lab2field.channel_experiment for the design.
Outputs: channel_injection_runs.csv (one row per seed and rho), channel_injection_summary.csv (mean, SD)
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from lab2field import caches
from lab2field import channel_experiment as ce
from lab2field.paths import result_path

RHOS = [1.0, 0.9, 0.7, 0.5]


def main():
    d = ce.lab_windows()
    EA, EB = caches.load_filter_pair("AB")
    rows = []
    for seed in ce.SEEDS:
        des = ce.design(d, seed, RHOS)
        tests = {k: ce.pick(a, EA, EB) for k, a in ce.test_assignments(d.y, des.neutral).items()}
        for rho in RHOS:
            X_tr = ce.pick(des.train_assign[rho], EA, EB)
            P = {k: np.zeros(len(d.y)) for k in tests}
            for f in range(ce.K_FOLDS):
                tr, te = des.folds != f, des.folds == f
                clf = ce.probe().fit(X_tr[tr], d.y[tr])
                for k, X in tests.items():
                    P[k][te] = clf.predict_proba(X[te])[:, 1]
            r = dict(rho=rho, seed=seed, train_agreement=float(np.mean(des.train_assign[rho] == np.where(d.y == 1, "A", "B"))))
            r.update({f"auc_{k}": roc_auc_score(d.y, p) for k, p in P.items()})
            r["collapse"] = r["auc_matched"] - r["auc_swapped"]
            rows.append(r)
        print(f"  seed {seed} done", flush=True)
    runs = pd.DataFrame(rows)
    runs.to_csv(result_path("channel_injection_runs.csv"), index=False)
    summary = runs.drop(columns="seed").groupby("rho").agg(["mean", "std"]).round(3)
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.to_csv(result_path("channel_injection_summary.csv"))
    print(summary.to_string())


if __name__ == "__main__":
    main()
