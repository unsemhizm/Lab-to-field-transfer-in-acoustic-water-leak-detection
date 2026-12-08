"""Unit-level evaluation.

Window scores are always averaged to the evaluation unit (lab scenario, field site, logger
station) before an AUC is computed; windows of one unit are not independent observations.

Bootstrap conventions used in the paper
---------------------------------------
* class-stratified: leak and no-leak units are resampled separately, so every replicate keeps
  both classes and the AUC is always defined;
* 5,000 replicates, percentile interval 2.5-97.5;
* a fresh ``numpy.random.default_rng(42)`` per quantity, unless an experiment states otherwise.

Resampling leak units first and no-leak units second, with ``rng.choice`` on either unit
indices or unit scores, consumes the generator identically; both forms used in the original
scripts therefore give the same interval.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

N_BOOT = 5000
SEED = 42


# --------------------------------------------------------------------------- aggregation
def unit_scores(scores, labels, units, extra: dict | None = None) -> pd.DataFrame:
    """Mean window score per unit, sorted by unit name. Columns: unit, y, score (+ extra columns, first value)."""
    df = pd.DataFrame({"unit": np.asarray(units), "y": np.asarray(labels), "score": np.asarray(scores, dtype=float)})
    agg = {"y": ("y", "first"), "score": ("score", "mean")}
    for name, values in (extra or {}).items():
        df[name] = np.asarray(values)
        agg[name] = (name, "first")
    return df.groupby("unit", sort=True).agg(**agg).reset_index()


def auc(y, s) -> float:
    return float(roc_auc_score(np.asarray(y, dtype=int), np.asarray(s, dtype=float)))


def threshold_metrics(y, s, threshold: float = 0.5) -> dict:
    """Accuracy, sensitivity and specificity of the decision score >= threshold."""
    y = np.asarray(y, dtype=int)
    pred = np.asarray(s, dtype=float) >= threshold
    return dict(acc=float((pred == y).mean()), sens=float(pred[y == 1].mean()), spec=float((~pred[y == 0]).mean()))


# --------------------------------------------------------------------------- bootstrap
def stratified_indices(y, rng: np.random.Generator) -> np.ndarray:
    """One class-stratified bootstrap replicate: resampled leak indices, then no-leak indices."""
    y = np.asarray(y)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    return np.r_[rng.choice(pos, len(pos), True), rng.choice(neg, len(neg), True)]


def bootstrap_aucs(y, s, n_boot: int = N_BOOT, rng: np.random.Generator | None = None, seed: int = SEED) -> np.ndarray:
    """AUC of every class-stratified bootstrap replicate."""
    rng = np.random.default_rng(seed) if rng is None else rng
    y, s = np.asarray(y, dtype=int), np.asarray(s, dtype=float)
    out = np.empty(n_boot)
    for b in range(n_boot):
        i = stratified_indices(y, rng)
        out[b] = roc_auc_score(y[i], s[i])
    return out


def bootstrap_ci(y, s, n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, float]:
    """95% percentile interval of the unit-level AUC."""
    a = bootstrap_aucs(y, s, n_boot, seed=seed)
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


def auc_with_ci(y, s, n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, float, float]:
    return (auc(y, s), *bootstrap_ci(y, s, n_boot, seed))


def paired_difference(y, s1, s2, n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, float, float]:
    """AUC(s1) - AUC(s2) on the same units, with a paired stratified bootstrap interval."""
    rng = np.random.default_rng(seed)
    y, s1, s2 = np.asarray(y, dtype=int), np.asarray(s1, dtype=float), np.asarray(s2, dtype=float)
    d = np.empty(n_boot)
    for b in range(n_boot):
        i = stratified_indices(y, rng)
        d[b] = roc_auc_score(y[i], s1[i]) - roc_auc_score(y[i], s2[i])
    return auc(y, s1) - auc(y, s2), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


# --------------------------------------------------------------------------- permutation tests
def exact_permutation_p(y, s) -> tuple[float, int]:
    """One-sided exact permutation p-value of the AUC: share of all label arrangements with AUC >= observed.

    With k leak units out of n there are C(n, k) arrangements (e.g. 165 for 3 of 11 sites), so the
    smallest attainable p-value is 1 / C(n, k).
    """
    y, s = np.asarray(y, dtype=int), np.asarray(s, dtype=float)
    obs = roc_auc_score(y, s)
    n, k = len(y), int(y.sum())
    hits = total = 0
    for idx in combinations(range(n), k):
        yy = np.zeros(n, dtype=int)
        yy[list(idx)] = 1
        hits += roc_auc_score(yy, s) >= obs - 1e-12
        total += 1
    return hits / total, total


def holm(p) -> np.ndarray:
    """Holm step-down adjusted p-values (family = all values passed)."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.empty(len(p))
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p) - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


# --------------------------------------------------------------------------- split-family summaries
def summarize_splits(values_auc, values_acc) -> dict:
    """Mean / SD / median / min AUC and mean accuracy over few-label splits (Table D2-D3 format)."""
    a = np.asarray(values_auc, dtype=float)
    return dict(n_splits=len(a), mean_auc=float(a.mean()), sd_auc=float(a.std(ddof=1)) if len(a) > 1 else np.nan,
                median_auc=float(np.median(a)), min_auc=float(a.min()), mean_acc_05=float(np.mean(values_acc)))
