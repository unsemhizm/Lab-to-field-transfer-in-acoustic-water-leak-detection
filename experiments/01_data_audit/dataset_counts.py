"""Table 1-2, Section 2.3: file, unit and recording-time counts of the Hong Kong depot.

Reads WAV headers and file names only; no audio sample and no model.
  Hydrophones  : per file-name group the sample rate, sites, files and recording times (HHMM in the name)
  Noise loggers: per class (4096 Hz files) stations, files, and how many names carry a time stamp,
                 split into night (00:00-05:59) and day/evening.
Output: dataset_counts.csv
"""
import pandas as pd

from lab2field import data, dsp, paths
from lab2field.paths import result_path


def main():
    rows = []
    for f in (paths.HYDROPHONES).glob("*/*.wav"):
        p = f.name.split(".")
        rows.append(dict(sensor="hydrophone", cls=f.parent.name, group=p[0], unit=".".join(p[:2]),
                         sr=dsp.header_sample_rate(f), hhmm=p[3]))
    for f, label, station, folder in data.noise_logger_files(only_4096=False):
        rows.append(dict(sensor="noise_logger", cls="Leak" if label else "No-Leak", group=folder, unit=station,
                         sr=dsp.header_sample_rate(f), hhmm=data.noise_logger_time(f.stem)))
    df = pd.DataFrame(rows)
    hour = pd.to_numeric(df.hhmm.str[:2], errors="coerce")
    df["time_class"] = hour.map(lambda h: "none" if pd.isna(h) else ("night" if h < 6 else "day_evening"))

    def counts(x):
        return dict(n_units=x.unit.nunique(), n_files=len(x), night=int((x.time_class == "night").sum()),
                    day_evening=int((x.time_class == "day_evening").sum()), no_time=int((x.time_class == "none").sum()))

    out = []
    for (c, g, sr), x in df[df.sensor == "hydrophone"].groupby(["cls", "group", "sr"]):
        out.append(dict(sensor="hydrophone", cls=c, group=g, sr=sr, **counts(x), time_range=f"{x.hhmm.min()}–{x.hhmm.max()}"))
    nl = df[df.sensor == "noise_logger"]
    for c, x in nl[nl.sr == 4096].groupby("cls"):
        out.append(dict(sensor="noise_logger_4096", cls=c, group="all", sr=4096, **counts(x), time_range=""))
    ex = nl[nl.sr != 4096]
    out.append(dict(sensor="noise_logger_excluded", cls=";".join(sorted(ex.group.unique())),
                    group="", sr=";".join(map(str, sorted(ex.sr.unique()))), n_units=ex.unit.nunique(), n_files=len(ex),
                    night=0, day_evening=0, no_time=0, time_range=""))
    res = pd.DataFrame(out)
    res.to_csv(result_path("dataset_counts.csv"), index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
