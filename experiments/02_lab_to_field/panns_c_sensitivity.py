"""Table 5 note, Table A3 note: PANNs linear probe with C = 0.1 and C = 0.01 on both tasks, GPU.

The lab validation used C = 0.1 and the field transfer C = 0.01; here both tasks are run with both values.
  lab    40-fold leave-one-scenario-out over the 40 lab scenarios (experiment-67 solver)
  field  lab training split -> 18 hydrophone sites (zero-shot)
Output: panns_c_sensitivity.csv (AUC, accuracy / sensitivity / specificity at 0.5, 8092 Hz AUC, device AUC)
"""
import numpy as np
import pandas as pd
import torch

from lab2field import caches, linear, metrics
from lab2field.paths import result_path
from lab2field.runtime import SEED, require_cuda, seed_everything

DEV = require_cuda()


def t(x):
    return torch.as_tensor(x, dtype=torch.float32, device=DEV)


def main():
    seed_everything(SEED)
    win = caches.load_windows()
    E, meta = caches.load_panns(), win.meta
    rows = []

    m40 = win.mask(domain="lab", kind="clean") & (meta.group != "Background Noise").to_numpy()
    g, y = meta.group.to_numpy(dtype=str)[m40], meta.y.to_numpy(dtype=int)[m40]
    Et, yt = t(E[m40]), t(y)
    scenarios = sorted(pd.unique(g))
    y_lab = np.array([y[g == e][0] for e in scenarios])
    for C in (0.1, 0.01):
        s = np.array([float(linear.fit_predict_standardized(Et[g != e], yt[g != e], Et[g == e], C=C, **linear.EXP67_SOLVER)[0].mean())
                      for e in scenarios])
        rows.append(dict(task="lab LOEO, 40 scenarios", C=C, auc=metrics.auc(y_lab, s), **metrics.threshold_metrics(y_lab, s)))

    lab_tr, field = win.mask(domain="lab", kind="clean", split="train"), win.mask(domain="hydro", kind="clean")
    fm = meta.loc[field].reset_index(drop=True)
    X_lab = t(E[lab_tr])
    mu, sd = linear.standardize_fit(X_lab)
    for C in (0.1, 0.01):
        w, b = linear.fit_logistic((X_lab - mu) / sd, t(meta.y.to_numpy(dtype=np.float32)[lab_tr]), C=C)
        u = metrics.unit_scores(linear.predict_logistic((t(E[field]) - mu) / sd, w, b), fm.y, fm.group, extra={"sr": fm.sr})
        in8 = (u.sr == 8092).to_numpy()
        rows.append(dict(task="field zero-shot, 18 sites", C=C, auc=metrics.auc(u.y, u.score),
                         **metrics.threshold_metrics(u.y, u.score), auc_8092=metrics.auc(u.y[in8], u.score[in8]),
                         device_auc=metrics.auc(in8.astype(int), u.score)))
    out = pd.DataFrame(rows).round(4)
    out.to_csv(result_path("panns_c_sensitivity.csv"), index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
