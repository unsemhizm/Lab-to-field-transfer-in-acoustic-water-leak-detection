"""Intermediate arrays shared by experiments.

Each cache is produced by one pipeline script (``pipeline/``) and read here. Row order is part of
the format; it follows data.list_recordings() and the window order within each recording.

    windows.npz          common-band 2 s windows of all recordings + metadata     pipeline/01_windows.py
    panns.npz            PANNs embedding of every window in windows.npz            pipeline/02_panns.py
    panns_channel_aug.npz  2 random-channel copies of every clean lab window       pipeline/03_channel_copies.py
    field_bank.npz       hydrophone feature bank (78-d + PANNs, with augmentations) pipeline/04_field_bank.py
    noise_logger_panns.npz  PANNs of the 4096 Hz noise-logger windows              pipeline/05_noise_logger.py
    lab_hand.npz         78-d features of lab windows (train / val)               pipeline/06_lab_hand.py
    filter_pair_<name>.npz  PANNs of lab windows through a simulated channel pair  pipeline/03_channel_copies.py
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .paths import cache_path


def _require(name: str):
    p = cache_path(name)
    if not p.exists():
        raise SystemExit(f"Cache {p} is missing; run the pipeline step that produces it (see caches.py).")
    return p


@dataclass
class Windows:
    W: np.ndarray          # (N, 8192) float32, RMS-normalised common-band windows
    meta: pd.DataFrame     # domain, kind ('clean' / 'aug'), y, group, split, rec, sr

    def mask(self, **conditions) -> np.ndarray:
        m = np.ones(len(self.meta), dtype=bool)
        for col, val in conditions.items():
            m &= (self.meta[col].isin(val) if isinstance(val, (list, tuple, set)) else self.meta[col] == val).to_numpy()
        return m


def load_windows() -> Windows:
    d = np.load(_require("windows.npz"), allow_pickle=True)
    return Windows(d["W"], pd.DataFrame(list(d["meta"])))


def load_panns() -> np.ndarray:
    return np.load(_require("panns.npz"))["E"]


def load_channel_copies() -> np.ndarray:
    """(2, N_lab_clean, 2048): PANNs of two random-channel copies of each clean lab window."""
    return np.load(_require("panns_channel_aug.npz"))["E"]


def load_filter_pair(name: str) -> tuple[np.ndarray, np.ndarray]:
    z = np.load(_require(f"filter_pair_{name}.npz"))
    return z["EA"], z["EB"]


@dataclass
class FieldBank:
    """Hydrophone feature bank: every recording, original and augmented copies, two representations."""
    hand_X: np.ndarray; hand_job: np.ndarray
    panns_X: np.ndarray; panns_job: np.ndarray
    jobs: np.ndarray        # (n_jobs, 3): recording index, augmentation index (-1 = original), seed
    rec_y: np.ndarray; rec_site: np.ndarray; rec_sr: np.ndarray

    def clean(self, kind: str):
        """Original (non-augmented) windows: X, recording index, label, site, sample rate."""
        X, job = (self.hand_X, self.hand_job) if kind == "hand" else (self.panns_X, self.panns_job)
        keep = self.jobs[job, 1] == -1
        rec = self.jobs[job[keep], 0].astype(int)
        return (X[keep].astype(np.float32), rec, self.rec_y.astype(int)[rec],
                self.rec_site.astype(str)[rec], self.rec_sr.astype(int)[rec])


def load_field_bank() -> FieldBank:
    b = np.load(_require("field_bank.npz"), allow_pickle=True)
    return FieldBank(b["hX"], b["hjob"], b["pE"], b["pjob"], b["jobs"], b["rec_y"], b["rec_site"], b["rec_sr"])


def load_noise_logger_panns():
    z = np.load(_require("noise_logger_panns.npz"), allow_pickle=True)
    return z["E"].astype(np.float32), z["y"].astype(int), z["group"].astype(str)


def load_lab_hand():
    z = np.load(_require("lab_hand.npz"), allow_pickle=True)
    return z["X"], z["y"], z["split"]
