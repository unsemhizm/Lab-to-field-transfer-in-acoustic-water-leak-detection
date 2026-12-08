"""Section 4.4: LR-PRIOR against zero-shot and field-only, compared split by split (2+2 design).

The 84 splits are not independent (each holds out 1 of only 3 leak sites and shares sites with other
splits), so the comparison is descriptive: mean and median difference, wins / ties / losses, overall
and per held-out leak site (the only independent unit, n = 3). No p-value is reported on purpose.
Input: fewshot_panns_splits.csv. Output: fewshot_paired_splits.csv
"""
import pandas as pd

from lab2field.paths import result_path

PAIRS = [("PANNs S4 LR-PRIOR l=0.1", "PANNs S0 LAB"), ("PANNs S4 LR-PRIOR l=0.1", "PANNs S1 FIELD")]


def summarise(d, a, b, scope):
    return dict(comparison=f"{a} - {b}", scope=scope, n_splits=len(d), mean_delta=d.mean(), median_delta=d.median(),
                wins=int((d > 1e-9).sum()), ties=int((d.abs() <= 1e-9).sum()), losses=int((d < -1e-9).sum()))


def main():
    r = pd.read_csv(result_path("fewshot_panns_splits.csv"))
    r = r[r.design == "2+2"]
    w = r.pivot_table(index=["split_id", "heldout_positive_site"], columns="strategy", values="auc").reset_index()
    rows = []
    for a, b in PAIRS:
        rows.append(summarise(w[a] - w[b], a, b, "all splits"))
        for held, g in w.groupby("heldout_positive_site"):
            rows.append(summarise(g[a] - g[b], a, b, f"held-out {held}"))
    out = pd.DataFrame(rows).round(4)
    out.to_csv(result_path("fewshot_paired_splits.csv"), index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
