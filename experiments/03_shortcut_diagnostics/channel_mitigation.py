"""Figure 6c, Appendix B (Table B3): four corrections inside the controlled channel experiment (lab data only).

Methods (settings fixed in advance; no field data):
  baseline  no correction
  aug       training rows plus their 2 random-channel copies
  leace     closed-form linear concept erasure of the channel (shrinkage 1e-3)
  inlp      iterative null-space projection, 3 iterations of a C = 0.1 channel probe
  devnorm   standardisation within each channel with training statistics
Per rho in {1.0, 0.9, 0.7} and 10 seeds: AUC under matched / swapped / neutral channels and the balanced
accuracy of a channel probe trained on the corrected embeddings. Primary tests: aug vs baseline on the
swapped and neutral AUC, paired Wilcoxon over seeds, Holm over the 6 tests. Seeds re-draw assignments
of the same lab data, so the p-values are descriptive. devnorm at rho = 1 erases the class with the
channel (constant 0.5) and is reported as not applicable; the channel probe is undefined for aug.

Outputs: channel_mitigation_runs.csv, channel_mitigation_summary.csv, channel_mitigation_tests.csv
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from lab2field import caches
from lab2field import channel_experiment as ce
from lab2field.paths import result_path

RHOS = [1.0, 0.9, 0.7]
METHODS = ["baseline", "aug", "leace", "inlp", "devnorm"]


def fit_leace(X, z, lam=1e-3):
    X = X.astype(np.float64)
    mu = X.mean(0)
    Xc = X - mu
    cov = Xc.T @ Xc / len(X)
    ev, V = np.linalg.eigh(cov + lam * np.trace(cov) / len(cov) * np.eye(len(cov)))
    sxz = Xc.T @ (z - z.mean()) / len(X)
    u = V @ ((V.T @ sxz) / np.sqrt(ev))
    a = V @ (np.sqrt(ev) * (V.T @ u)) / (u @ u)
    b = V @ ((V.T @ u) / np.sqrt(ev))
    return lambda X2, zz: X2 - np.outer((X2 - mu) @ b, a)


def fit_inlp(X, z, iters=3):
    mu, sd = X.mean(0), X.std(0) + 1e-8
    Xs, dirs = (X - mu) / sd, []
    for _ in range(iters):
        w = LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced").fit(Xs, z).coef_[0]
        w = w / np.linalg.norm(w)
        dirs.append(w)
        Xs = Xs - np.outer(Xs @ w, w)

    def transform(X2, zz):
        Z = (X2 - mu) / sd
        for w in dirs:
            Z = Z - np.outer(Z @ w, w)
        return Z
    return transform


def fit_devnorm(X, z):
    st = {g: (X[z == g].mean(0), X[z == g].std(0) + 1e-8) for g in (0, 1)}
    return lambda X2, zz: np.where((zz == 1)[:, None], (X2 - st[1][0]) / st[1][1], (X2 - st[0][0]) / st[0][1])


IDENTITY = lambda *a: (lambda X, z: X)  # noqa: E731
CORRECTIONS = {"baseline": IDENTITY, "aug": IDENTITY, "leace": fit_leace, "inlp": fit_inlp, "devnorm": fit_devnorm}


def main():
    d = ce.lab_windows()
    EA, EB = caches.load_filter_pair("AB")
    copies = caches.load_channel_copies()
    rows = []
    for seed in ce.SEEDS:
        des = ce.design(d, seed, RHOS)
        tests = ce.test_assignments(d.y, des.neutral)
        for rho in RHOS:
            a_tr = des.train_assign[rho]
            X_all, z_all = ce.pick(a_tr, EA, EB), (a_tr == "A").astype(int)
            for method in METHODS:
                P = {k: np.zeros(len(d.y)) for k in tests}
                channel_pred = np.zeros(len(d.y))
                for f in range(ce.K_FOLDS):
                    tr, te = np.where(des.folds != f)[0], np.where(des.folds == f)[0]
                    T = CORRECTIONS[method](X_all[tr], z_all[tr])
                    Xf, yf = T(X_all[tr], z_all[tr]), d.y[tr]
                    if method == "aug":
                        Xf, yf = ce.augmented(Xf, yf, copies, tr)
                    clf = ce.probe().fit(Xf, yf)
                    chan = ce.probe().fit(T(X_all[tr], z_all[tr]), z_all[tr])
                    for k, a in tests.items():
                        P[k][te] = clf.predict_proba(T(ce.pick(a, EA, EB)[te], (a[te] == "A").astype(int)))[:, 1]
                    zt = (des.neutral[te] == "A").astype(int)
                    channel_pred[te] = chan.predict(T(ce.pick(des.neutral, EA, EB)[te], zt))
                r = dict(rho=rho, seed=seed, method=method,
                         channel_probe_bal_acc=balanced_accuracy_score((des.neutral == "A").astype(int), channel_pred))
                r.update({f"auc_{k}": roc_auc_score(d.y, p) for k, p in P.items()})
                rows.append(r)
            print(f"  seed {seed} rho {rho} done", flush=True)
    runs = pd.DataFrame(rows)
    runs.to_csv(result_path("channel_mitigation_runs.csv"), index=False)

    runs.loc[runs.method == "aug", "channel_probe_bal_acc"] = np.nan
    na = (runs.method == "devnorm") & (runs.rho == 1.0)
    runs.loc[na, ["channel_probe_bal_acc", "auc_matched", "auc_swapped", "auc_neutral"]] = np.nan
    cols = ["channel_probe_bal_acc", "auc_matched", "auc_swapped", "auc_neutral"]
    summary = runs.groupby(["rho", "method"], sort=False)[cols].agg(["mean", "std"]).round(3)
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.to_csv(result_path("channel_mitigation_summary.csv"))
    tests = ce.paired_tests(runs[runs.method.isin(["baseline", "aug"])], ["rho"])
    tests.round(4).to_csv(result_path("channel_mitigation_tests.csv"), index=False)
    print(summary.to_string())
    print(tests.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
