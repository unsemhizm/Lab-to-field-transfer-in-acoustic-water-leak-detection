"""Recording inventory of the two open datasets.

Units of evaluation (the paper never scores single windows):

    lab          40 scenarios (+ background-noise recordings), from split_info.csv
    hydrophone   18 field sites; site name 'Leak_1.3' = class folder + first two file-name fields
    noise logger 30 stations; station 'L_00540' = class letter + logger id from the file name

Device structure of the hydrophone set: every 'Leak_1.x' file is recorded at 4096 Hz, every
'Leak_3.x' and 'No-Leak_2.x' file at 8092 Hz. Sample rate therefore predicts the label, which is
what the signal-free rule (baselines.py) exploits.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from . import dsp, paths

LEAK_8092_PREFIX = "Leak_3"
NOLEAK_8092_PREFIX = "No-Leak_2"

# 8092 Hz sites recorded 03:30-04:30 (the 'pure night' subset of Section 4.4 / Figure 10a)
NIGHT_8092_SITES = (
    "Leak_3.1", "Leak_3.2", "Leak_3.3",
    "No-Leak_2.1", "No-Leak_2.2", "No-Leak_2.3", "No-Leak_2.4",
)


@dataclass(frozen=True)
class Recording:
    domain: str      # 'lab' | 'hydro' | 'nl'
    path: Path
    label: int       # 1 = leak, 0 = no leak
    group: str       # evaluation unit: lab scenario, hydrophone site or noise-logger station
    split: str       # lab: 'train' / 'val'; field: 'test'
    exp: str = ""    # lab scenario name ('' for field)

    def as_dict(self) -> dict:
        return dict(domain=self.domain, path=str(self.path), label=self.label, group=self.group,
                    split=self.split, exp=self.exp)


def is_8092_site(site: str) -> bool:
    return LEAK_8092_PREFIX in site or NOLEAK_8092_PREFIX in site


def hydrophone_site(class_folder: str, file_name: str) -> str:
    """'Leak' + '1.3.01.0330.wav' -> 'Leak_1.3'."""
    p = file_name.split(".")
    return f"{class_folder}_{p[0]}.{p[1]}"


def logger_id(stem: str) -> str:
    """Logger id from a noise-logger file stem ('00540_20210422_0415' or 'NL_12846-...')."""
    t = re.split("[_-]", stem)
    return t[1] if len(t[0]) == 3 else t[0]


def noise_logger_station(label: int, stem: str) -> str:
    return f"{'L' if label else 'N'}_{logger_id(stem)}"


def noise_logger_time(stem: str) -> str | None:
    """HHMM time stamp at the end of a noise-logger file name, if present."""
    m = re.search(r"\d{8}[_-](\d{4})$", stem)
    return m.group(1) if m else None


# --------------------------------------------------------------------------- listings
def lab_recordings() -> list[Recording]:
    df = pd.read_csv(paths.SPLIT_INFO)
    return [Recording("lab", paths.data_path(r.file_path), int(r.label), r.exp_name, r.split, r.exp_name)
            for r in df[df.sensor_type == "hydrophone"].itertuples()]


def hydrophone_recordings() -> list[Recording]:
    out = []
    for folder, label in (("Leak", 1), ("No-Leak", 0)):
        for f in sorted((paths.HYDROPHONES / folder).glob("*.wav"), key=str):
            out.append(Recording("hydro", f, label, hydrophone_site(folder, f.name), "test"))
    return out


def noise_logger_files(only_4096: bool = True) -> list[tuple[Path, int, str, str]]:
    """(path, label, station, class folder) for every noise-logger WAV, in the canonical order.

    The canonical order (folders, then files, sorted as plain strings) is the row order of every cached
    noise-logger array; keep it when adding code that indexes those arrays.
    """
    out = []
    for d in sorted((p for p in paths.NOISE_LOGGERS.iterdir() if p.is_dir()), key=str):
        label = 0 if d.name.startswith("NoLeak") else 1
        for f in sorted(d.glob("*.wav"), key=str):
            if only_4096 and dsp.header_sample_rate(f) != 4096:
                continue   # the 8092 Hz files exist only in leak folders (device confound) -> excluded
            out.append((f, label, noise_logger_station(label, f.stem), d.name))
    return out


def noise_logger_recordings() -> list[Recording]:
    return [Recording("nl", f, y, st, "test") for f, y, st, _ in noise_logger_files()]


def list_recordings() -> list[Recording]:
    """Lab hydrophone, field hydrophone and 4096 Hz noise-logger recordings, in cache order."""
    return lab_recordings() + hydrophone_recordings() + noise_logger_recordings()


def load_signal(rec: Recording) -> tuple:
    """Signal at 4096 Hz and the native sample rate."""
    if rec.domain == "lab":
        return dsp.read_lab_raw(rec.path), dsp.LAB_SR
    return dsp.read_wav(rec.path)
