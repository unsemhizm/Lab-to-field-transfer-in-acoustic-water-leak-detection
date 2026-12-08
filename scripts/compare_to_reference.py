"""Compare a fresh run (results/runs) with the results the paper was written from (results/reference).

For every output that has a direct counterpart, rows are matched on key columns and the largest
absolute difference per value column is reported. Deterministic outputs (statistics, counts, CPU
models with fixed seeds) should agree to the stored precision (<= 5e-5); GPU-trained networks are
expected to differ within the run-to-run variation discussed in the paper.

    python scripts/compare_to_reference.py
"""
from __future__ import annotations

import pandas as pd

from lab2field.paths import REFERENCE_DIR, RESULTS_DIR

TOL = 5e-5

# new file, reference file, {new key: ref key} ('__row' = match by row order), {new value column: ref value column}, row filter on the reference
PAIRS = [
    ("unit_level_cis.csv", "experiment_73_unit_level_cis.csv", {"__row": "__row"},
     {"estimate": "estimate", "ci95_lo": "ci95_lo", "ci95_hi": "ci95_hi"}, None),
    ("unlabeled_methods_summary.csv", "experiment_75_unlabeled_methods_summary.csv", {"method": "method"},
     {c: c for c in ("auc_18", "ci95_lo", "ci95_hi", "auc_8092", "device_auc", "diff_vs_zero_shot", "diff_vs_rule")}, None),
    ("panns_c_sensitivity.csv", "experiment_77_panns_C_sensitivity.csv", {"task": "task", "C": "C"},
     {c: c for c in ("auc", "acc", "sens", "spec")}, None),
    ("hybrid_branch_summary.csv", "experiment_72_hybrid_summary.csv", {"n_sites": "n_sites"},
     {"site_auc": "site_auc", "ci95_lo": "ci95_lo", "ci95_hi": "ci95_hi", "acc": "acc_05", "sens": "sens_05", "spec": "spec_05"}, None),
    ("channel_aug_sklearn_sites.csv", "shortcut-field-transfer-per-site.csv", {"model": "model", "site": "site"}, {"p_leak": "p_leak"}, None),
    ("dataset_counts.csv", "experiment_76_dataset_counts.csv", {"sensor": "sensor", "cls": "cls", "group": "group"},
     {c: c for c in ("n_units", "n_files", "night", "day_evening", "no_time")}, None),
    ("noise_logger_metadata_rule.csv", "experiment_70_noise_logger_signal_free_baseline.csv", {"cue": "cue"},
     {c: c for c in ("best_direction_auc", "ci95_lo", "ci95_hi", "perm_p")}, None),
    ("nested_loso_sites.csv", "field-loso-combined-nested-per-site.csv", {"site": "site"}, {"score": "score"}, None),
    ("permutation_sanity.csv", "experiment_69_permutation_sanity.csv", {"feature": "feature", "permutation": "permutation"},
     {"site_auc": "site_auc"}, None),
    ("unlabeled_methods_sites.csv", "experiment_75_unlabeled_methods_site_scores.csv", {"method": "method", "unit": "group"},
     {"score": "p"}, None),
    ("fewshot_paired_splits.csv", "experiment_74_fewshot_paired_splits.csv", {"__row": "__row"},
     {c: c for c in ("mean_delta", "median_delta", "wins", "ties", "losses")}, None),
]


def compare(new, ref, keys, values, row_filter):
    a, b = pd.read_csv(RESULTS_DIR / new), pd.read_csv(REFERENCE_DIR / ref)
    if row_filter:
        b = b.query(row_filter)
    a, b = a.assign(__row=range(len(a))), b.reset_index(drop=True).assign(__row=range(len(b)))   # same row order
    b = b.rename(columns={v: k for k, v in keys.items()} | {v: f"{k}__ref" for k, v in values.items()})
    m = a.merge(b[list(keys) + [f"{k}__ref" for k in values]], on=list(keys), how="inner")
    if m.empty:
        return [(new, "-", "no matching rows", "")]
    out = []
    for col in values:
        diff = (pd.to_numeric(m[col], errors="coerce") - pd.to_numeric(m[f"{col}__ref"], errors="coerce")).abs().max()
        out.append((new, col, f"{diff:.2e}", "ok" if diff <= TOL else "DIFFERS"))
    return out


def main():
    rows = []
    for new, ref, keys, values, flt in PAIRS:
        if not (RESULTS_DIR / new).exists():
            rows.append((new, "-", "not run yet", ""))
            continue
        try:
            rows += compare(new, ref, keys, values, flt)
        except KeyError as e:
            rows.append((new, "-", f"column mismatch: {e}", "check docs/reference_map.md"))
    table = pd.DataFrame(rows, columns=["output", "column", "max_abs_difference", "status"])
    table.to_csv(RESULTS_DIR / "comparison_to_reference.csv", index=False)
    print(table.to_string(index=False))
    print("\nsaved:", RESULTS_DIR / "comparison_to_reference.csv")


if __name__ == "__main__":
    main()
