"""Figure 6b, Appendix B: how small a channel difference is enough to be learned? (lab data only)

Opposing linear spectral tilts give channels A and B that differ by 1-24 dB between 50 and 1946 Hz.
For each contrast: (i) how well can the two channels be told apart when both are applied to the same
windows (paired channel probe, balanced accuracy); (ii) the controlled channel experiment at rho in
{1.0, 0.9} with and without channel augmentation. Also a post-hoc description of the measured
spectral difference between the 4096 Hz and 8092 Hz field devices (leak sites only, site-balanced).

Outputs: channel_strength_runs.csv, channel_strength_summary.csv, channel_strength_tests.csv,
         channel_strength_probe.csv, channel_strength_lab_spectrum.csv, field_device_spectrum_difference.csv
"""
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from lab2field import caches, splits
from lab2field import channel_experiment as ce
from lab2field.channels import tilt
from lab2field.dsp import SR
from lab2field.paths import result_path

CONTRASTS_DB = [1, 3, 6, 9, 12, 18, 24]
RHOS = [1.0, 0.9]


def paired_channel_probe(d, EA, EB, seed):
    """Can a probe tell channel A from B when both are applied to the same source windows?"""
    folds = splits.group_folds(d.groups, ce.K_FOLDS, np.random.default_rng(seed))
    X = np.concatenate([EA, EB])
    labels = np.r_[np.ones(len(d.y), int), np.zeros(len(d.y), int)]
    f2 = np.r_[folds, folds]
    pred = np.zeros(len(labels), dtype=int)
    for f in range(ce.K_FOLDS):
        pred[f2 == f] = ce.probe().fit(X[f2 != f], labels[f2 != f]).predict(X[f2 == f])
    return balanced_accuracy_score(labels, pred)


def lab_spectrum_contrast(W, contrast):
    """Measured A-minus-B output spectrum difference of the tilt pair (dB)."""
    a, b = tilt(W, float(contrast), +1.0), tilt(W, float(contrast), -1.0)
    freq = np.fft.rfftfreq(W.shape[1], d=1 / SR)
    band = (freq >= 50.0) & (freq <= 1946.0)
    pa, pb = (np.mean(np.abs(np.fft.rfft(x, axis=1)) ** 2, axis=0) for x in (a, b))
    diff = 10.0 * np.log10(np.maximum(pa[band], 1e-30) / np.maximum(pb[band], 1e-30))
    edge = max(1, int(0.05 * band.sum()))
    return dict(target_contrast_db=contrast, mean_abs_difference_db=np.mean(np.abs(diff)), mean_signed_difference_db=np.mean(diff),
                low_edge_db=np.mean(diff[:edge]), high_edge_db=np.mean(diff[-edge:]))


def field_device_difference(win):
    """Post hoc: 8092 Hz minus 4096 Hz mean log power over leak sites (site-balanced; not source-matched)."""
    m = win.mask(domain="hydro") & (win.meta.y == 1).to_numpy()
    W, meta = win.W[m].astype(np.float32), win.meta.loc[m].reset_index(drop=True)
    freq = np.fft.rfftfreq(W.shape[1], d=1 / SR)
    band = (freq >= 50.0) & (freq <= 1946.0)
    power = np.abs(np.fft.rfft(W, axis=1)) ** 2
    spectra = {}
    for site, idx in meta.groupby("group", sort=True).groups.items():
        ix = np.asarray(list(idx), dtype=int)
        spectra.setdefault(int(meta.loc[ix[0], "sr"]), []).append(10.0 * np.log10(np.maximum(power[ix].mean(axis=0), 1e-30)))
    diff = (np.stack(spectra[8092]).mean(axis=0) - np.stack(spectra[4096]).mean(axis=0))[band]
    return pd.DataFrame({"frequency_hz": freq[band], "difference_8092_minus_4096_db": diff})


def main():
    d = ce.lab_windows()
    win = caches.load_windows()
    W = win.W[win.mask(domain="lab", kind="clean")].astype(np.float32)
    copies = caches.load_channel_copies()
    rows, probe_rows, spectrum_rows = [], [], []
    for contrast in CONTRASTS_DB:
        EA, EB = caches.load_filter_pair(f"tilt_{contrast}db")
        spectrum_rows.append(lab_spectrum_contrast(W, contrast))
        for seed in ce.SEEDS:
            probe_rows.append(dict(contrast_db=contrast, seed=seed, paired_channel_probe_bal_acc=paired_channel_probe(d, EA, EB, seed)))
        for seed in ce.SEEDS:
            des = ce.design(d, seed, RHOS)
            assign = ce.test_assignments(d.y, des.neutral)
            tests = {k: ce.pick(a, EA, EB) for k, a in assign.items()}
            for rho in RHOS:
                X_tr = ce.pick(des.train_assign[rho], EA, EB)
                P = {m: {k: np.zeros(len(d.y)) for k in tests} for m in ("baseline", "aug")}
                for f in range(ce.K_FOLDS):
                    tr, te = np.where(des.folds != f)[0], np.where(des.folds == f)[0]
                    base = ce.probe().fit(X_tr[tr], d.y[tr])
                    aug = ce.probe().fit(*ce.augmented(X_tr[tr], d.y[tr], copies, tr))
                    for k, Xt in tests.items():
                        P["baseline"][k][te] = base.predict_proba(Xt[te])[:, 1]
                        P["aug"][k][te] = aug.predict_proba(Xt[te])[:, 1]
                agreement = np.mean(des.train_assign[rho] == assign["matched"])
                for method, cond in P.items():
                    rows.append(dict(contrast_db=contrast, rho=rho, seed=seed, method=method, train_agreement=agreement,
                                     **{f"auc_{k}": roc_auc_score(d.y, p) for k, p in cond.items()}))
        print(f"  {contrast} dB done", flush=True)

    runs = pd.DataFrame(rows)
    probe = pd.DataFrame(probe_rows)
    runs.to_csv(result_path("channel_strength_runs.csv"), index=False)
    probe.groupby("contrast_db").paired_channel_probe_bal_acc.agg(["mean", "std"]).round(3).to_csv(result_path("channel_strength_probe.csv"))
    cols = ["train_agreement", "auc_matched", "auc_swapped", "auc_neutral"]
    summary = runs.groupby(["contrast_db", "rho", "method"], sort=False)[cols].agg(["mean", "std"]).round(3)
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.to_csv(result_path("channel_strength_summary.csv"))
    ce.paired_tests(runs, ["contrast_db", "rho"]).round(4).to_csv(result_path("channel_strength_tests.csv"), index=False)
    pd.DataFrame(spectrum_rows).to_csv(result_path("channel_strength_lab_spectrum.csv"), index=False)
    field_device_difference(win).to_csv(result_path("field_device_spectrum_difference.csv"), index=False)
    print(summary.to_string())


if __name__ == "__main__":
    main()
