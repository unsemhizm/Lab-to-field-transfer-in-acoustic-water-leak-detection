# Reference results (read-only)

These are the result files the manuscript's numbers were read from, produced by the project's original
scripts before the code was reorganised into this repository. File names, column names and labels
(partly Turkish) are kept exactly as they were, so that every number in the paper can be traced to them.

They are **not** outputs of a fresh run. A fresh run writes to `results/runs/`.

What they are used for:

* `tests/` checks that the repository's statistics reproduce them exactly;
* `scripts/compare_to_reference.py` compares a fresh run with them;
* `figures/make_figures.py` draws the paper's figures from them by default (`--source runs` uses a fresh run);
* when `data/processed/` is not available, two steps (HybridLeakDetector head, LeakNet intervals) fall
  back to the saved LeakNet scores and HybridLeakDetector features here and mark their output with
  `input_source = REFERENCE`. Such rows are recomputed from saved inputs, not reproduced from raw data.

Do not edit these files. `docs/reference_map.md` maps each file to the paper item and the script that
replaces the original one; it also lists the known differences between these files and the current code.
