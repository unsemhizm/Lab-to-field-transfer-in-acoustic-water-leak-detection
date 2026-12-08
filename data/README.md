# Data

The two lab tables are part of the repository. The audio is downloaded from the original records with

    lab2field-fetch-data            # installed by `pip install -e .`; add --legacy for the lab accelerometer
                                    # and pressure data used only by the legacy models

which verifies every file against the SHA-256 hash published by Mendeley and arranges the files as shown
below. To use data that are already elsewhere, point `LAB2FIELD_DATA` to a folder with this layout.

| Dataset | Source | Licence |
|---|---|---|
| Laboratory PVC test bed (Aghashahi, Sela & Banks, 2023) | Mendeley Data, https://doi.org/10.17632/tbrnp6vrnj.1 | CC BY 4.0 |
| Hong Kong field recordings (Tijani et al., 2022) | Mendeley Data, https://doi.org/10.17632/hkn8mxcjyz.1 | CC BY 4.0 |

```
data/
  split_info.csv        included: lab file list, labels, scenario names, train / validation split
  metadata.csv          included: lab file metadata (legacy HybridLeakDetector code only)
  raw/
    lab/Hydrophone/...                       lab hydrophone .raw files (8000 Hz, 32-bit PCM)
    lab/Accelerometer/..., lab/Dynamic Pressure Sensor/...   (legacy models only)
    field/hong_kong/Hydrophones/Leak/*.wav, No-Leak/*.wav
    field/hong_kong/Noise Loggers/<class folders>/*.wav
  processed/            lab spectrograms and accelerometer windows (*.npy) used by LeakNet; see below
```

Columns of `split_info.csv`: `file_path`, `sensor_type` (hydrophone / accelerometer / pressure),
`sensor_id`, `label` (1 = leak), `leak_type`, `layout`, `flow`, `background_noise`, `exp_name` (scenario),
`split`. The paths in `file_path` are resolved against `LAB2FIELD_DATA`.

If the field recordings sit in a folder with another name, set `LAB2FIELD_FIELD_FOLDER` to that name
instead of renaming it.

`processed/` is required only by the LeakNet scripts (legacy/leaknet_loeo.py,
experiments/02_lab_to_field/hydrophone_resnet_transfer.py). The script that originally produced these
files is not part of the project archive (docs/reference_map.md, issue 1); they are distributed with the
repository release as an input until that step is reconstructed.

