"""Signal-free baselines: scores computed without reading a single audio sample.

They are not leak detectors. They measure how much of a reported score can be obtained from
the recording conditions alone, and every model result in the paper is compared with them.
"""
from __future__ import annotations

import numpy as np


def sample_rate_rule(sample_rates) -> np.ndarray:
    """Hydrophone rule of Table 5: 4096 Hz header -> 1.0, any other rate (8092 Hz) -> 0.5.

    Only the ranking matters for the AUC; 0.5 is a tie value, so a 0.5-threshold decision is not
    defined for this rule.
    """
    return np.where(np.asarray(sample_rates) == 4096, 1.0, 0.5)


def best_direction_auc(raw_auc: float) -> float:
    """A metadata cue may separate the classes in either direction; report the better one."""
    return max(raw_auc, 1.0 - raw_auc)
