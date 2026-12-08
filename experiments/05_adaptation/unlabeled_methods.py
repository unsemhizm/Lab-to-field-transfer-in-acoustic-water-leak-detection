"""Table 7, Figure 8, Section 4.4: label-free corrections on the 18 hydrophone sites, one GPU run.

A PANNs linear classifier (C = 0.01, balanced) is trained on the lab training split only and applied
to the field windows under five conditions:
  zero_shot          lab model as is
  channel_aug        lab model retrained with 2 random-channel copies of every lab window
  coral_global       field embeddings CORAL-aligned to the lab embeddings (all sites together)
  coral_per_device   CORAL alignment separately for the 4096 Hz and 8092 Hz recordings
  zscore_per_device  each device standardised by its own field statistics
None of them uses a field label. Every method is compared with zero-shot and with the signal-free
sample-rate rule by a paired, class-stratified bootstrap over sites.

Outputs: unlabeled_methods_sites.csv (per site x method), unlabeled_methods_summary.csv
Runtime: ~1 min on an RTX 4050.
"""
import numpy as np
import pandas as pd
import torch

from lab2field import caches, linear, metrics
from lab2field.baselines import sample_rate_rule
from lab2field.paths import result_path
from lab2field.runtime import SEED, require_cuda, seed_everything

DEV = require_cuda()


def t(x):
    return torch.as_tensor(x, dtype=torch.float32, device=DEV)


def main():
    seed_everything(SEED)
    win = caches.load_windows()
    E, E_aug = caches.load_panns(), caches.load_channel_copies()
    lab_clean = win.mask(domain="lab", kind="clean")
    lab_tr = win.mask(domain="lab", kind="clean", split="train")
    field = win.mask(domain="hydro", kind="clean")
    fm = win.meta.loc[field].reset_index(drop=True)
    X_lab, y_lab, X_field = E[lab_tr], win.meta.y.to_numpy(dtype=np.float32)[lab_tr], E[field]

    mu_l, sd_l = linear.standardize_fit(t(X_lab))
    w_l, b_l = linear.fit_logistic((t(X_lab) - mu_l) / sd_l, t(y_lab), C=0.01)

    X_coral = linear.coral_align(X_lab, X_field, shrink=1e-2, device=DEV)
    X_coral_dev, X_z = np.zeros_like(X_field), np.zeros_like(X_field)
    for sr in (4096, 8092):
        idx = (fm.sr == sr).to_numpy()
        X_coral_dev[idx] = linear.coral_align(X_lab, X_field[idx], shrink=1e-2, device=DEV)
        m, s = linear.standardize_fit(t(X_field[idx]))
        X_z[idx] = ((t(X_field[idx]) - m) / s).cpu().numpy()

    X_aug = np.concatenate([X_lab, *E_aug[:, lab_tr[lab_clean], :]], axis=0)     # lab windows + 2 channel copies
    y_aug = np.tile(y_lab, 1 + E_aug.shape[0])
    mu_a, sd_a = linear.standardize_fit(t(X_aug))
    w_a, b_a = linear.fit_logistic((t(X_aug) - mu_a) / sd_a, t(y_aug), C=0.01)

    window_scores = {
        "zero_shot": linear.predict_logistic((t(X_field) - mu_l) / sd_l, w_l, b_l),
        "channel_aug": linear.predict_logistic((t(X_field) - mu_a) / sd_a, w_a, b_a),
        "coral_global": linear.predict_logistic((t(X_coral) - mu_l) / sd_l, w_l, b_l),
        "coral_per_device": linear.predict_logistic((t(X_coral_dev) - mu_l) / sd_l, w_l, b_l),
        "zscore_per_device": linear.predict_logistic(t(X_z), w_l, b_l),
    }
    sites = pd.concat([metrics.unit_scores(p, fm.y, fm.group, extra={"sr": fm.sr}).assign(method=name)
                       for name, p in window_scores.items()], ignore_index=True)
    sites.to_csv(result_path("unlabeled_methods_sites.csv"), index=False)

    zs = sites[sites.method == "zero_shot"]
    y, rule = zs.y.to_numpy(), sample_rate_rule(zs.sr)
    rows = []
    for name in window_scores:
        d = sites[sites.method == name]
        s, in8 = d.score.to_numpy(), (d.sr == 8092).to_numpy()
        lo, hi = metrics.bootstrap_ci(y, s)
        dz, dr = metrics.paired_difference(y, s, zs.score.to_numpy()), metrics.paired_difference(y, s, rule)
        rows.append(dict(method=name, auc_18=metrics.auc(y, s), ci95_lo=lo, ci95_hi=hi,
                         auc_8092=metrics.auc(y[in8], s[in8]), device_auc=metrics.auc(in8.astype(int), s),
                         mean_p_4096_leak=s[~in8].mean(), mean_p_8092=s[in8].mean(),
                         diff_vs_zero_shot=dz[0], diff_vs_zero_shot_lo=dz[1], diff_vs_zero_shot_hi=dz[2],
                         diff_vs_rule=dr[0], diff_vs_rule_lo=dr[1], diff_vs_rule_hi=dr[2]))
    out = pd.DataFrame(rows).round(4)
    out.to_csv(result_path("unlabeled_methods_summary.csv"), index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
