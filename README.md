# Lab-to-field transfer in acoustic water-leak detection: an evaluation on open data

Code, reference results and figures for the paper.

Models trained on open acoustic leak data are often reported at 90–100 % accuracy. This repository
contains the evaluation behind our paper, which asks how much of that score comes from the leak sound
and how much from the evaluation design and the recording conditions. It proposes no new model. It
applies one evaluation framework to two open sources: a laboratory PVC test bed and the Hong Kong field
depot. All field results are exploratory: they rest on one depot and a small number of sites.

<p align="center"><img src="figures/output/fig01_evaluation_framework.png" width="760"></p>

The framework has two parts that need no new data collection:

- **Evaluate on independent units, not windows.** Scores are averaged per lab scenario (40), field site
  (18) or noise-logger station (30) before any AUC is computed.
- **Compare every result with a signal-free rule.** The rule reads only the sample rate in the WAV
  header (4096 Hz → 1.0, 8092 Hz → 0.5) and never touches the audio.

## Q1. Does a lab model transfer to the field?

Lab models that reach an AUC of up to 0.97 on held-out lab scenarios fall to 0.10–0.33 on the 18 field
hydrophone sites. The signal-free rule reaches 0.85 on the same sites, and no transferred model beats
it. The highest field result (0.75, a model trained on lab hydrophone data only) drops to 0.21–0.50
inside a single device and cannot be separated from the device difference.

<p align="center"><img src="figures/output/fig04_lab_and_field_roc.png" width="760"></p>

Scripts: `experiments/02_lab_to_field/`, `legacy/` (the project's own LeakNet and HybridLeakDetector).

## Q2. Where do high field scores come from?

On the 30 noise-logger stations, accuracy with window splits is 95–99 %. It falls to 50–63 % when the
test station is removed from training, because the earlier splits let the same station's background
sound appear in both training and test.

<p align="center"><img src="figures/output/fig07_split_ladder_results.png" width="760"></p>

Frozen PANNs embeddings of the field windows separate the recording device and the recording time
independently of the leak. A controlled lab experiment shows the mechanism: when a small channel
difference coincides with the class during training, the model learns the channel instead of the leak.
When the channel assignment is reversed at test time, the AUC falls below 0.5.

<p align="center"><img src="figures/output/fig06_channel_shortcut.png" width="760"></p>

Scripts: `experiments/03_shortcut_diagnostics/`, `experiments/04_split_ladder/`.

## Q3. How far do corrections go with no or very few labels?

Random channel augmentation brings the device dependence of the scores down to chance level (device
AUC 0.948 → 0.507). The gain in leak separation stays uncertain: site AUC 0.638 (95 % CI 0.363–0.900),
and the interval of the improvement over zero-shot touches zero. Unlabelled alignment (CORAL, per-device
z-scores) does not help. With 2 leak and 2 no-leak field sites, a lab-anchored linear model (LR-PRIOR)
is steadier than fine-tuning. This evidence is weak, because the 8092 Hz subset has only 3 leak sites,
and what is learned does not carry over to the second device. No model meets both conditions of the
decision criterion: beat the signal-free rule, and stay above chance within a single device.

<p align="center"><img src="figures/output/fig08_channel_augmentation_sites.png" width="760"></p>

Scripts: `experiments/05_adaptation/`. Appendix analyses: `experiments/06_appendix/`.

All ten figures of the paper are drawn by `figures/make_figures.py` from the result files.

## Repository layout

```
src/lab2field/        shared code: data inventory, signal processing, features, models,
                      GPU linear models, unit-level metrics, signal-free baselines, splits
pipeline/             raw audio -> cached windows, embeddings and feature banks (steps 01-05)
experiments/          one script per result, grouped by paper section
  01_data_audit/            Section 2   data counts, metadata-only rule for the noise loggers
  02_lab_to_field/          Section 4.1 Q1
  03_shortcut_diagnostics/  Section 4.2 Q2
  04_split_ladder/          Section 4.3
  05_adaptation/            Section 4.4 Q3
  06_appendix/              Appendices C-D
legacy/               LeakNet and HybridLeakDetector training code, vendored with path changes only
figures/              make_figures.py -> figures/output/ (PNG 600 dpi and vector PDF)
results/reference/    the result files the paper's numbers were read from (original names)
scripts/              run_all.py (whole pipeline), compare_to_reference.py
tests/                checks the statistics against results/reference (no data, no GPU needed)
docs/reference_map.md paper item -> script -> output -> reference file, and known issues
```

## Reproducing the results

```
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121   # CUDA build of PyTorch first
pip install -e .                          # the package, its pinned dependencies and the command below
lab2field-fetch-data                      # downloads both datasets from Mendeley Data, checks SHA-256
python -m pytest                          # statistics vs. reference results (~3 min, no data needed)
python figures/make_figures.py            # Figures 1-10 from results/reference
```

`lab2field-fetch-data` puts the lab hydrophone data (64 MB zip) and the Hong Kong depot (~250 MB) under
`data/raw/` in the layout the code expects. Re-running it skips intact files. pip itself downloads no
data. The full pipeline then needs a CUDA GPU:

```
python scripts/run_all.py --list          # 36 steps with device and approximate runtime
python scripts/run_all.py                 # about 13 h on a laptop GPU (see "Independent re-run")
python scripts/compare_to_reference.py
```

Statistics (bootstrap intervals, exact permutation tests, Holm correction) are deterministic, and the
tests check that they reproduce the reference files exactly. CPU models use fixed seeds. GPU-trained
networks are not bit-for-bit deterministic, which is why the paper reports two LeakNet repeats. A fresh
run is expected to fall within that variation.

On Windows with a non-UTF-8 system locale (for example cp1254), set `PYTHONUTF8=1` before installing and
running; otherwise paths and CSV files with non-ASCII characters are read in the wrong encoding.

## Independent re-run (December 2026)

Eren Bezgin re-ran the whole pipeline from a clean checkout on a second machine (laptop RTX 4060):
35 of 36 steps completed, 799.9 min net (steps 08 and 09, the LeakNet
repeats, take about 4 h each). We then re-ran every step whose result differed on the original laptop
RTX 4050. What this showed:

- **Identical to the reference:** dataset counts, the sampling-rate rule (0.850), PANNs zero-shot
  (0.325), channel augmentation (0.6375, device AUC 0.5065), nested LOSO (0.700), the split ladder,
  the channel experiments and their Holm-corrected tests, the noise-logger metadata rule, the
  recording-time controls and every LR-PRIOR value on PANNs embeddings (Table D2: 0.8512 / 0.9266 /
  0.9365; noise logger 0.635, metal pipes 0.7778; pure-night 1+1 and 2+2 1.000).
- **Close:** LeakNet lab LOEO 0.961 / 0.898 (paper repeats 0.965 / 0.867); the HybridLeakDetector
  hydrophone branch 0.125 (RTX 4060) and 0.163 (RTX 4050), paper 0.150.
- **Retrained networks vary more than the paper's two repeats suggest.** The hydrophone ResNet gave a
  field AUC of 0.750 on the RTX 4050 (the paper's value) but 0.900 on the RTX 4060; its 8092 Hz AUC
  was 0.167 and 0.667 (paper 0.500). The common-band ResNet zero-shot field rows ranged 0.05-0.46
  across the two runs (paper 0.10-0.54). The qualitative conclusions (no lab model transfers; in the Table D2
  layout LR-PRIOR is at least as good as full fine-tuning) held in every run; single-run network numbers should be read with this
  spread in mind.
- **Fixed in this repository:** the LR-PRIOR solver (an undamped Newton step diverged on field data;
  see `src/lab2field/linear.py`), Figure 8 column naming, the run-summary merge, the noise-logger
  time-of-day note, and dependency pins (PyWavelets 1.8.0, openpyxl, pytest < 9, transformers < 4.58
  for the AST appendix). Remaining differences are listed in `docs/reference_map.md`.

We thank Eren Bezgin for the independent re-run, which found the LR-PRIOR divergence and most of the
environment issues above.

## Compute

Every step that extracts embeddings or trains a network runs on the GPU and stops if CUDA is not
available; there is no silent CPU fallback. The remaining CPU steps are small scikit-learn and XGBoost
fits (seconds to minutes each). They are kept as published, because moving them to the GPU would change
the stored numbers in the last digits.

## Data

Both datasets are on Mendeley Data under CC BY 4.0 (lab: 10.17632/tbrnp6vrnj.1, field: 10.17632/hkn8mxcjyz.1).
They are fetched from there rather than copied into this repository, so the original records stay the
single versioned source and their authors are credited; see `data/README.md`.

## Licence

- Code: MIT License (`LICENSE`).
- Results, figures and the lab file tables: CC BY 4.0 (`LICENSE-results`).
- Raw audio: not included; CC BY 4.0 by the dataset authors (see Data above).
