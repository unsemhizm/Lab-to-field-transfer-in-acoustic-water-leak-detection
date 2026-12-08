"""lab2field: evaluation code for lab-to-field transfer in acoustic water-leak detection.

The package holds everything that more than one experiment needs:

    paths      where raw data, caches and results live (overridable by environment variables)
    runtime    GPU selection, seeding, run logging
    dsp        resampling, band-pass filtering, windowing, RMS normalisation, file readers
    data       the recording inventory (lab scenarios, field hydrophone sites, noise-logger stations)
    features   hand-crafted F68/INV features and frozen PANNs CNN14 embeddings
    spectra    log-STFT inputs for the convolutional models
    models     network definitions (common-band ResNet, hydrophone ResNet, MLP heads)
    linear     GPU logistic regression (plain, balanced, lab-anchored LR-PRIOR) and CORAL
    metrics    unit-level AUC, bootstrap intervals, exact permutation tests, Holm correction
    baselines  signal-free rules that never read the audio
    splits     few-label site combinations, inner validation splits, the split ladder
    caches     reading and writing the intermediate arrays shared by experiments
"""

__version__ = "1.0.0"
