"""Characterisation tests: the package's statistics reproduce the saved reference results exactly.

These tests need only results/reference/ (no raw data, no GPU) and run in about a minute. They pin
the statistical layer of the paper: unit-level AUC, class-stratified bootstrap intervals, paired
bootstrap differences, exact permutation tests, Holm correction, the signal-free rule and the
split-by-split few-label comparison.
"""
import numpy as np
import pandas as pd
import pytest

from lab2field import metrics, splits
from lab2field.baselines import sample_rate_rule
from lab2field.paths import REFERENCE_DIR

REF = REFERENCE_DIR


def ref(name):
    return pd.read_csv(REF / name)


def close(a, b, tol=5e-5):
    """Reference files store values rounded to 4 decimals."""
    assert abs(float(a) - float(b)) <= tol, (a, b)


@pytest.fixture(scope="module")
def cis():
    return ref("experiment_73_unit_level_cis.csv").set_index("quantity")


def test_leaknet_loeo_intervals(cis):
    for f, q in (("loeo_detay_44828027.csv", "LeakNet lab LOEO run 1"), ("loeo_detay_c8612ab3.csv", "LeakNet lab LOEO run 2")):
        d = ref(f)
        est, lo, hi = metrics.auc_with_ci(d.true, d.prob)
        close(est, cis.loc[q, "estimate"]); close(lo, cis.loc[q, "ci95_lo"]); close(hi, cis.loc[q, "ci95_hi"])


def test_field_sites_rule_and_paired_differences(cis):
    ps = ref("shortcut-field-transfer-per-site.csv")
    a = ps[ps.model == "lab_only"].sort_values("site").reset_index(drop=True)
    b = ps[ps.model == "lab_channel_aug"].sort_values("site").reset_index(drop=True)
    y, rule = a.y.to_numpy(), sample_rate_rule(a.sr)
    expected = {
        "PANNs zero-shot, 18 sites": metrics.auc_with_ci(y, a.p_leak),
        "PANNs + channel aug, 18 sites": metrics.auc_with_ci(y, b.p_leak),
        "Signal-free WAV-header rule, 18 sites": metrics.auc_with_ci(y, rule),
        "Paired diff: channel aug − zero-shot": metrics.paired_difference(y, b.p_leak, a.p_leak),
        "Paired diff: channel aug − signal-free rule": metrics.paired_difference(y, b.p_leak, rule),
    }
    for q, (est, lo, hi) in expected.items():
        close(est, cis.loc[q, "estimate"]); close(lo, cis.loc[q, "ci95_lo"]); close(hi, cis.loc[q, "ci95_hi"])
    close(metrics.auc(y, rule), 0.85)


def test_nested_loso_interval(cis):
    n = ref("field-loso-combined-nested-per-site.csv")
    est, lo, hi = metrics.auc_with_ci(n.y, n.score)
    q = "Nested LOSO, 18 sites"
    close(est, cis.loc[q, "estimate"]); close(lo, cis.loc[q, "ci95_lo"]); close(hi, cis.loc[q, "ci95_hi"])


def test_unlabeled_methods_summary():
    """Table 7 numbers from the saved per-site scores of the single GPU run."""
    site = ref("experiment_75_unlabeled_methods_site_scores.csv")
    summary = ref("experiment_75_unlabeled_methods_summary.csv").set_index("method")
    zs = site[site.method == "zero_shot"].sort_values("group")
    y, rule = zs.y.to_numpy(), sample_rate_rule(zs.sr)
    for name in summary.index:
        d = site[site.method == name].sort_values("group")
        s, in8 = d.p.to_numpy(), (d.sr == 8092).to_numpy()
        lo, hi = metrics.bootstrap_ci(y, s)
        dz, dr = metrics.paired_difference(y, s, zs.p.to_numpy()), metrics.paired_difference(y, s, rule)
        r = summary.loc[name]
        close(metrics.auc(y, s), r.auc_18); close(lo, r.ci95_lo); close(hi, r.ci95_hi)
        close(metrics.auc(in8.astype(int), s), r.device_auc)
        close(dz[0], r.diff_vs_zero_shot); close(dz[1], r.diff_vs_zero_shot_lo); close(dz[2], r.diff_vs_zero_shot_hi)
        close(dr[0], r.diff_vs_rule); close(dr[1], r.diff_vs_rule_lo); close(dr[2], r.diff_vs_rule_hi)


def test_hybrid_branch_summary():
    site, s = ref("experiment_72_hybrid_site_scores.csv"), ref("experiment_72_hybrid_summary.csv").iloc[0]
    lo, hi = metrics.bootstrap_ci(site.y, site.score)
    tm = metrics.threshold_metrics(site.y, site.score)
    close(metrics.auc(site.y, site.score), s.site_auc); close(lo, s.ci95_lo); close(hi, s.ci95_hi)
    close(tm["acc"], s.acc_05); close(tm["sens"], s.sens_05); close(tm["spec"], s.spec_05)


def test_holm_matches_mitigation_tests():
    """p is stored rounded to 4 decimals (exact Wilcoxon p = 2/1024 is stored as 0.0020), so the
    recomputed Holm value can differ by up to (number of tests) x 5e-5."""
    for name in ("shortcut-mitigation-tests.csv", "shortcut-outfamily-tests.csv"):
        t = ref(name)
        assert np.allclose(metrics.holm(t.p), t.p_holm, atol=len(t) * 5e-5)
    exact = np.full(6, 2 / 1024)
    close(metrics.holm(exact)[0], 0.0117)


def test_exact_permutation_counts():
    y = np.r_[np.ones(3), np.zeros(8)]
    p, n = metrics.exact_permutation_p(y, np.r_[3.0, 2.0, 1.0, np.zeros(8)])
    assert n == 165 and p == pytest.approx(1 / 165)
    p, n = metrics.exact_permutation_p(np.r_[np.ones(3), np.zeros(4)], np.arange(7)[::-1].astype(float))
    assert n == 35 and p == pytest.approx(1 / 35)


def test_few_label_split_counts():
    pos, neg = ["L1", "L2", "L3"], [f"N{i}" for i in range(8)]
    assert [len(splits.few_label_splits(pos, neg, kp, kn)) for kp, kn in ((1, 1), (1, 2), (2, 2), (2, 4))] == [24, 84, 84, 210]


def test_fewshot_paired_split_summary():
    """Section 4.4: LR-PRIOR vs zero-shot over 84 splits: 31 better, 44 equal, 9 worse."""
    r = ref("experiment_61_full_2plus2_panns_raw.csv")
    w = r.pivot_table(index=["split_id", "heldout_positive_site"], columns="strategy", values="auc").reset_index()
    d = w["PANNs S4 LR-PRIOR l=0.1"] - w["PANNs S0 LAB"]
    assert (int((d > 1e-9).sum()), int((d.abs() <= 1e-9).sum()), int((d < -1e-9).sum())) == (31, 44, 9)
    e = ref("experiment_74_fewshot_paired_splits.csv").iloc[0]
    close(d.mean(), e.mean_delta); close(d.median(), e.median_delta)


def test_threshold_metrics_of_panns_field_transfer():
    """Table 5 PANNs field row: 33.3 % / 40.0 % / 25.0 % at 0.5 (filled in from the saved site scores)."""
    ps = ref("shortcut-field-transfer-per-site.csv")
    a = ps[ps.model == "lab_only"]
    tm = metrics.threshold_metrics(a.y, a.p_leak)
    close(tm["acc"], 1 / 3, 1e-9); close(tm["sens"], 0.4, 1e-9); close(tm["spec"], 0.25, 1e-9)
