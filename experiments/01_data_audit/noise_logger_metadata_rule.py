"""Section 2.3: how well do file-name and header metadata alone separate the 30 noise-logger stations?

Exploratory, post-hoc control. No audio is read. Station-level cues:
  duration_s   mean recording length          (visible to a model)
  year, month  mean recording date            (visible to a model)
  n_recordings number of WAV files per station (campaign structure, not visible to a model)
AUC is reported in the better direction; 95% CI from 5000 class-stratified bootstrap replicates;
p from 10000 random label permutations. One generator (seed 42) is shared by all cues in this order.
Output: noise_logger_metadata_rule.csv
"""
import numpy as np
import pandas as pd
import soundfile as sf

from lab2field import data, metrics
from lab2field.baselines import best_direction_auc
from lab2field.paths import result_path
from lab2field.runtime import SEED

CUES = ["duration_s", "year", "month", "n_recordings"]


def file_date(stem: str) -> str:
    import re
    return next(x for x in re.split("[_-]", stem) if len(x) == 8 and x.isdigit())


def main():
    rows = []
    for f, label, station, _ in data.noise_logger_files():
        date = file_date(f.stem)
        rows.append(dict(file=f.name, y=label, station=station, duration_s=round(sf.info(str(f)).duration, 1),
                         year=int(date[:4]), month=int(date[4:6]), hhmm=data.noise_logger_time(f.stem)))
    df = pd.DataFrame(rows)
    st = df.groupby("station").agg(y=("y", "first"), duration_s=("duration_s", "mean"), year=("year", "mean"),
                                   month=("month", "mean"), n_recordings=("file", "size"))
    rng = np.random.default_rng(SEED)
    y = st.y.to_numpy()
    out = []
    for cue in CUES:
        s = st[cue].to_numpy(dtype=float)
        raw = metrics.auc(y, s)
        best = best_direction_auc(raw)
        boots = metrics.bootstrap_aucs(y, s, 5000, rng=rng)
        boots = boots if raw >= 0.5 else 1 - boots
        perm = np.array([best_direction_auc(metrics.auc(rng.permutation(y), s)) for _ in range(10000)])
        out.append(dict(cue=cue, model_visible=cue != "n_recordings", n_stations=len(st), raw_auc_higher_is_leak=raw,
                        best_direction_auc=best, ci95_lo=np.percentile(boots, 2.5), ci95_hi=np.percentile(boots, 97.5),
                        perm_p=(1 + np.sum(perm >= best)) / (1 + len(perm))))
    # descriptive note row (no AUC): how many file names carry a time stamp, and how many are at night
    hour = pd.to_numeric(df.hhmm.str[:2], errors="coerce")
    cover = "; ".join(f"{name} {int(hour[df.y == lab].notna().sum())}/{int((df.y == lab).sum())} files "
                      f"(night {int((hour[df.y == lab] < 6).sum())})" for name, lab in (("leak", 1), ("no-leak", 0)))
    res = pd.DataFrame(out).round(4)
    res = pd.concat([res, pd.DataFrame([dict(cue="time_of_day_coverage", model_visible=True, n_stations=len(st),
                                             notes=f"time in name: {cover}")])], ignore_index=True)
    res.to_csv(result_path("noise_logger_metadata_rule.csv"), index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
