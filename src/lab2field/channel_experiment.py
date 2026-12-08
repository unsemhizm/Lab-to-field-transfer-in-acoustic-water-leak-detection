"""Controlled channel experiment on lab data (Section 4.2, Figure 6, Appendix B).

Two simulated recording channels, A and B, play the role of two devices. In training, each lab
recording goes through A if it is a leak recording and through B otherwise, except that with
probability 1 - rho the assignment is swapped; rho is therefore the class-channel agreement.
The classifier is then tested on held-out lab scenarios under three channel assignments:
  matched  leak -> A, no-leak -> B      (the training correlation continues)
  swapped  leak -> B, no-leak -> A      (the correlation is reversed)
  neutral  channel drawn at random per recording, independent of class
If the classifier learned the leak, the three AUCs agree; if it learned the channel, matched stays
high and swapped collapses.

Random design per seed (identical consumption order in every script that uses it):
  1. permutation of scenario groups -> 5 folds
  2. one uniform number per recording -> neutral assignment
  3. for each rho in order: one uniform number per recording -> swap decision
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import caches, metrics, splits

K_FOLDS = 5
SEEDS = range(10)


@dataclass
class LabDesignData:
    y: np.ndarray        # window labels
    groups: np.ndarray   # scenario of each window (fold unit)
    rec: np.ndarray      # recording of each window (channel-assignment unit)


def lab_windows() -> LabDesignData:
    win = caches.load_windows()
    m = win.meta.loc[win.mask(domain="lab", kind="clean")].reset_index(drop=True)
    return LabDesignData(m.y.to_numpy(), m.group.to_numpy(), m.rec.to_numpy())


@dataclass
class Design:
    folds: np.ndarray
    neutral: np.ndarray            # 'A' / 'B' per window
    train_assign: dict             # rho -> 'A' / 'B' per window


def design(d: LabDesignData, seed: int, rhos) -> Design:
    rng = np.random.default_rng(seed)
    folds = splits.group_folds(d.groups, K_FOLDS, rng)
    urec = np.unique(d.rec)
    neutral_draw = dict(zip(urec, rng.random(len(urec))))
    neutral = np.array(["A" if neutral_draw[r] < .5 else "B" for r in d.rec])
    rec_y = pd.Series(d.y).groupby(d.rec).first()
    base = np.where(rec_y.loc[d.rec].to_numpy() == 1, "A", "B")
    train_assign = {}
    for rho in rhos:
        flip_rec = dict(zip(urec, [rng.random() > rho for _ in urec]))
        flip = np.array([flip_rec[r] for r in d.rec])
        train_assign[rho] = np.where(flip, np.where(base == "A", "B", "A"), base)
    return Design(folds, neutral, train_assign)


def test_assignments(y, neutral) -> dict:
    return {"matched": np.where(y == 1, "A", "B"), "swapped": np.where(y == 1, "B", "A"), "neutral": neutral}


def pick(assign, EA, EB) -> np.ndarray:
    """Embedding of each window under its assigned channel."""
    return np.where((assign == "A")[:, None], EA, EB)


def probe():
    """Balanced L2 logistic regression on standardised embeddings (C = 0.1)."""
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced"))


def augmented(X, y, copies, rows):
    """Training rows plus their random-channel copies."""
    return np.concatenate([X] + [e[rows] for e in copies]), np.concatenate([y] * (1 + len(copies)))


def paired_tests(runs: pd.DataFrame, by: list[str], metrics_cols=("auc_swapped", "auc_neutral"),
                 method="aug", baseline="baseline") -> pd.DataFrame:
    """Paired Wilcoxon of method - baseline over seeds for each block; Holm over all rows returned."""
    rows = []
    for key, block in runs.groupby(by):
        key = key if isinstance(key, tuple) else (key,)
        a = block[block.method == method].sort_values("seed")
        b = block[block.method == baseline].sort_values("seed")
        for m in metrics_cols:
            diff = a[m].to_numpy() - b[m].to_numpy()
            rows.append(dict(zip(by, key), metric=m, delta_mean=diff.mean(), delta_std=diff.std(ddof=1),
                             p=wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0))
    out = pd.DataFrame(rows)
    out["p_holm"] = metrics.holm(out.p)
    return out
