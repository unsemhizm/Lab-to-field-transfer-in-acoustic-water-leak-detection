"""Table 5, Section 4.1 and 4.4: unit-level confidence intervals and paired differences from saved unit scores.

No model is trained. Inputs are the per-unit scores written by other scripts:
  leaknet_loeo_run1.csv, leaknet_loeo_run2.csv   LeakNet lab LOEO (legacy/leaknet_loeo.py, two repeats)
  channel_aug_sklearn_sites.csv                  PANNs zero-shot and channel augmentation (06_appendix)
  nested_loso_sites.csv                          nested LOSO (05_adaptation/nested_loso.py)
The signal-free sample-rate rule is evaluated on the same 18 hydrophone sites.
If the LeakNet step could not run (it needs data/processed/), the LeakNet scores saved for the paper in
results/reference/ are used and the column `input_source` says so.
Bootstrap: 5000 class-stratified replicates, fresh numpy default_rng(42) per quantity.

Output: unit_level_cis.csv
"""
import pandas as pd

from lab2field import metrics
from lab2field.baselines import sample_rate_rule
from lab2field.paths import REFERENCE_DIR, result_path


def main():
    rows, sources = [], []
    reference_runs = {1: "loeo_detay_44828027.csv", 2: "loeo_detay_c8612ab3.csv"}
    for run in (1, 2):
        fresh = result_path(f"leaknet_loeo_run{run}.csv")
        if fresh.exists():
            d, src = pd.read_csv(fresh), "fresh run"
        else:
            d, src = pd.read_csv(REFERENCE_DIR / reference_runs[run]), "REFERENCE scores (LeakNet step not run)"
            print(f"NOTE: {fresh.name} not found; using results/reference/{reference_runs[run]}")
        rows.append((f"LeakNet lab LOEO, repeat {run}", len(d), *metrics.auc_with_ci(d.true, d.prob)))
        sources.append(src)

    ps = pd.read_csv(result_path("channel_aug_sklearn_sites.csv"))
    a = ps[ps.model == "lab_only"].sort_values("site").reset_index(drop=True)
    b = ps[ps.model == "lab_channel_aug"].sort_values("site").reset_index(drop=True)
    assert (a.site.to_numpy() == b.site.to_numpy()).all()
    y, rule = a.y.to_numpy(), sample_rate_rule(a.sr)
    rows.append(("PANNs zero-shot, 18 sites", 18, *metrics.auc_with_ci(y, a.p_leak)))
    rows.append(("PANNs + channel augmentation, 18 sites", 18, *metrics.auc_with_ci(y, b.p_leak)))
    rows.append(("signal-free sample-rate rule, 18 sites", 18, *metrics.auc_with_ci(y, rule)))
    rows.append(("paired difference: channel augmentation - zero-shot", 18, *metrics.paired_difference(y, b.p_leak, a.p_leak)))
    rows.append(("paired difference: channel augmentation - rule", 18, *metrics.paired_difference(y, b.p_leak, rule)))

    n = pd.read_csv(result_path("nested_loso_sites.csv"))
    rows.append(("nested LOSO, 18 sites", len(n), *metrics.auc_with_ci(n.y, n.score)))

    out = pd.DataFrame(rows, columns=["quantity", "n_units", "estimate", "ci95_lo", "ci95_hi"]).round(4)
    out["input_source"] = sources + ["fresh run"] * (len(out) - len(sources))
    out.to_csv(result_path("unit_level_cis.csv"), index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
