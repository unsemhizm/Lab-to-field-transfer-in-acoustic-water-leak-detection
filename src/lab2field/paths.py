"""File-system layout.

Defaults follow the repository layout; each root can be moved with an environment variable:

    LAB2FIELD_DATA          raw audio and lab spectrograms          (default: <repo>/data)
    LAB2FIELD_FIELD_FOLDER  name of the field folder under data/raw/field (default: hong_kong)
    LAB2FIELD_CACHE         windows, embeddings, feature banks      (default: <repo>/cache)
    LAB2FIELD_RESULTS       outputs of a fresh run                  (default: <repo>/results/runs)

The two lab tables (split_info.csv, metadata.csv) are part of the repository and are always read
from <repo>/data, wherever the raw audio is.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = Path(os.environ.get("LAB2FIELD_DATA", REPO_ROOT / "data"))
CACHE_DIR = Path(os.environ.get("LAB2FIELD_CACHE", REPO_ROOT / "cache"))
RESULTS_DIR = Path(os.environ.get("LAB2FIELD_RESULTS", REPO_ROOT / "results" / "runs"))
REFERENCE_DIR = REPO_ROOT / "results" / "reference"
FIGURES_DIR = REPO_ROOT / "figures" / "output"

SPLIT_INFO = REPO_ROOT / "data" / "split_info.csv"     # lab files, labels, scenarios, train / validation split
METADATA = REPO_ROOT / "data" / "metadata.csv"         # lab file metadata (legacy HybridLeakDetector code)
LAB_RAW = DATA_DIR / "raw" / "lab" / "Hydrophone"
FIELD_RAW = DATA_DIR / "raw" / "field" / os.environ.get("LAB2FIELD_FIELD_FOLDER", "hong_kong")
HYDROPHONES = FIELD_RAW / "Hydrophones"
NOISE_LOGGERS = FIELD_RAW / "Noise Loggers"
LAB_SPECTROGRAMS = DATA_DIR / "processed"


def data_path(relative: str) -> Path:
    """Resolve a path stored in split_info.csv (e.g. 'data\\raw\\lab\\...') against DATA_DIR."""
    parts = Path(relative.replace("\\", "/")).parts
    if parts and parts[0] == "data":
        parts = parts[1:]
    return DATA_DIR.joinpath(*parts)


def result_path(name: str) -> Path:
    """Path for a fresh output file; the directory is created on first use."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    return RESULTS_DIR / name


def cache_path(name: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / name
