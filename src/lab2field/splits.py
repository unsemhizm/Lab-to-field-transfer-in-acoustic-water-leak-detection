"""Evaluation splits.

All splits are defined on evaluation units (scenarios, sites, stations), never on windows,
except for the first two rungs of the split ladder, whose purpose is to show what window
splits do.
"""
from __future__ import annotations

import itertools

import numpy as np

from .runtime import SEED


def few_label_splits(pos_units, neg_units, k_pos: int, k_neg: int) -> list[tuple[tuple, tuple]]:
    """Every choice of k_pos leak and k_neg no-leak training units (itertools order).

    On the 8092 Hz subset (3 leak, 8 no-leak sites) this gives 24 splits for 1+1, 84 for 1+2
    and 2+2, and 210 for 2+4.
    """
    return [(p, n) for p in itertools.combinations(sorted(pos_units), k_pos)
            for n in itertools.combinations(sorted(neg_units), k_neg)]


def inner_validation_split(train_units, unit_label: dict, ratio: float = 0.15, seed: int = SEED):
    """Class-stratified hold-out of whole units for early stopping (15 % of each class, at least one)."""
    rng = np.random.default_rng(seed)
    c0 = [u for u in train_units if unit_label[u] == 0]
    c1 = [u for u in train_units if unit_label[u] == 1]
    rng.shuffle(c0)
    rng.shuffle(c1)
    n0 = max(1, round(len(c0) * ratio))
    n1 = max(1, round(len(c1) * ratio))
    return c0[n0:] + c1[n1:], c0[:n0] + c1[:n1]


def group_folds(groups, k: int, rng: np.random.Generator) -> np.ndarray:
    """Random assignment of whole groups to k folds (used by the controlled channel experiment)."""
    unique = np.unique(groups)
    fold_of = dict(zip(rng.permutation(unique), np.arange(len(unique)) % k))
    return np.array([fold_of[g] for g in groups])


def disjoint_window_mask(recording_ids) -> np.ndarray:
    """Every second window of each recording: with 50 % overlap these windows share no samples."""
    rec = np.asarray(recording_ids)
    mask = np.zeros(len(rec), dtype=bool)
    for r in np.unique(rec):
        mask[np.where(rec == r)[0][::2]] = True
    return mask
