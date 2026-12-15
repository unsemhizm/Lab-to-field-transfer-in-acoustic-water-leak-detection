# Paper item → script → output → reference file

`results/reference/` keeps the result files the manuscript was written from, under their original
names. A fresh run writes the outputs in the third column to `results/runs/`;
`scripts/compare_to_reference.py` compares the two where the formats correspond.

| Paper item | Script | Output (results/runs) | Reference (results/reference) |
|---|---|---|---|
| Table 1-2, Section 2.3 | experiments/01_data_audit/dataset_counts.py | dataset_counts.csv | experiment_76_dataset_counts.csv |
| Section 2.3 (metadata rule, 0.793) | experiments/01_data_audit/noise_logger_metadata_rule.py | noise_logger_metadata_rule.csv | experiment_70_noise_logger_signal_free_baseline.csv |
| Table 5, Figure 4a (LeakNet) | legacy/leaknet_loeo.py --repeat 1 / 2 | leaknet_loeo_run1.csv, _run2.csv | loeo_detay_44828027.csv, loeo_detay_c8612ab3.csv |
| Table 5 (common-band ResNet, PANNs lab) | experiments/02_lab_to_field/common_band_resnet.py | common_band_resnet_loeo_transfer.csv | experiment_67_gpu_common_band_loeo_and_transfer.csv |
| Table 5 (LeakNet hydrophone branch) | experiments/02_lab_to_field/hydrophone_resnet_transfer.py | hydrophone_resnet_transfer.csv (+ _sites.csv) | experiment_65_resnet_cnn_field_transfer_gpu.csv |
| Table 5, Figure 4b (HybridLeakDetector) | legacy/hybrid/run14_hybrid_field_test.py → experiments/02_lab_to_field/hybrid_branch_transfer.py | hybrid_branch_sites.csv, hybrid_branch_summary.csv | experiment_72_hybrid_site_scores.csv, experiment_72_hybrid_summary.csv |
| Table 5 note, Table A3 note | experiments/02_lab_to_field/panns_c_sensitivity.py | panns_c_sensitivity.csv | experiment_77_panns_C_sensitivity.csv |
| Table 5 CIs, Section 4.1/4.4 differences | experiments/02_lab_to_field/unit_level_cis.py | unit_level_cis.csv | experiment_73_unit_level_cis.csv |
| Table 6 (probes) | experiments/03_shortcut_diagnostics/embedding_probes.py | embedding_probes.csv | shortcut-probe-results.csv |
| Table 6 (recording time), Figure 10a | experiments/03_shortcut_diagnostics/recording_time_controls.py | recording_time_controls.csv | experiment_66_gpu_night_matched_8092.csv |
| Figure 5 | experiments/03_shortcut_diagnostics/spectral_profiles.py | spectral_profiles.csv | experiment_71_spectral_profiles.csv |
| Figure 6b, Appendix B | experiments/03_shortcut_diagnostics/channel_injection.py | channel_injection_runs/summary.csv | shortcut-injection-runs/results.csv |
| Figure 6b-c, Appendix B (Table B3) | experiments/03_shortcut_diagnostics/channel_mitigation.py | channel_mitigation_runs/summary/tests.csv | shortcut-mitigation-runs/results/tests.csv |
| Appendix B (out of family) | experiments/03_shortcut_diagnostics/channel_out_of_family.py | channel_out_of_family_*.csv | shortcut-outfamily-*.csv |
| Figure 6c, Appendix B (tilts) | experiments/03_shortcut_diagnostics/channel_strength.py | channel_strength_*.csv | shortcut-strength-sensitivity-*.csv |
| Figure 7, Section 4.3, Table D1 | experiments/04_split_ladder/split_ladder.py | split_ladder.csv | experiment_65_split_and_feature_ladder_gpu.csv (noise loggers), experiment_68_hydrophone_ladder_rerun.csv (hydrophones) |
| Table 7, Figure 8 | experiments/05_adaptation/unlabeled_methods.py | unlabeled_methods_sites.csv, unlabeled_methods_summary.csv | experiment_75_unlabeled_methods_site_scores.csv, experiment_75_unlabeled_methods_summary.csv |
| Table D2, Figure 9 | experiments/05_adaptation/fewshot_backbones.py, then common_band_resnet.py | fewshot_backbones.csv, common_band_resnet_adaptation.csv | experiment_66_gpu_finetune_vs_lrprior.csv, experiment_67_gpu_2x2_backbone_adaptation_symmetry.csv |
| Section 4.4, Table D3 | experiments/05_adaptation/fewshot_panns.py | fewshot_panns_splits.csv, fewshot_panns_summary.csv | experiment_61/62/63_*_raw.csv and _summary.csv |
| Section 4.4 (31 / 44 / 9) | experiments/05_adaptation/fewshot_paired_splits.py | fewshot_paired_splits.csv | experiment_74_fewshot_paired_splits.csv |
| Figure 10b | experiments/05_adaptation/nested_loso.py | nested_loso_sites.csv, nested_loso_summary.csv | field-loso-combined-nested-per-site.csv, field-loso-combined-nested-results.csv |
| Figure 10c, Table D4 | experiments/05_adaptation/noise_logger_material.py | noise_logger_material.csv | experiment_66_gpu_material_and_coral.csv (part B) |
| Appendix D.4 | experiments/06_appendix/channel_aug_sklearn.py | channel_aug_sklearn_summary.csv, channel_aug_sklearn_sites.csv | shortcut-field-transfer-results.csv, shortcut-field-transfer-per-site.csv |
| Appendix C | experiments/06_appendix/zero_shot_embeddings.py | zero_shot_embeddings.csv | zero-shot-panns-ast-1-results.csv |
| Appendix C (Table C2) | experiments/06_appendix/frequency_ablation.py | frequency_ablation.csv | panns-frequency-ablation-results.csv |
| Section 3.6 | experiments/06_appendix/permutation_sanity.py | permutation_sanity.csv | experiment_69_permutation_sanity.csv |
| Figure 1-10 | figures/make_figures.py | figures/output/*.png, *.pdf | — |

## What was verified without re-running the experiments

`tests/test_reference_statistics.py` recomputes, with the package code, every statistic that is
derived from saved unit scores and checks it against the reference files: the LeakNet, PANNs,
signal-free-rule and nested-LOSO intervals of Table 5, the paired differences of Section 4.4, all of
Table 7, the HybridLeakDetector row, the Holm corrections of Appendix B, the exact permutation counts, and
the 31 / 44 / 9 split comparison. All pass.

The experiment scripts were ported from the original project code with the same operations, settings,
seeds and order of random draws; they have been checked by reading and compiling, not yet by a full
re-run. Run `scripts/run_all.py` and then `scripts/compare_to_reference.py` before relying on them.

## Known provenance issues (found while porting)

1. **Lab spectrograms (`data/processed/`)**: LeakNet and its hydrophone branch read precomputed lab
   spectrograms and accelerometer windows. The script that produced them is not in the project
   archive; the files are inputs of this repository until that step is reconstructed.
2. **Table D2, common-band ResNet rows**: the saved `experiment_66_gpu_finetune_vs_lrprior.csv` has
   three ResNet rows per setting while the current code produces four (it also adds a frozen +
   LR-PRIOR row). The CSV therefore comes from an earlier version of the script. In the current code
   the row labelled "zero-shot (network output)" in the paper is computed with the lab L2-LR head on
   the frozen features. A re-run settles the labels; the rows 1+1 / 2+2 for fine-tuning come from a
   separately trained base network, as in the original pipeline. *Re-run (December 2026):* with the lab
   L2-LR head the row gives 0.250 (1+1 and 2+2), not 0.500, and the fine-tuning rows move by up to
   0.21 with a freshly trained base network. The ResNet rows of Table D2 are therefore single-training
   values; the ordering LR-PRIOR > fine-tuning holds in both runs. Two further trainings on the
   original RTX 4050 gave 0.167 / 0.167 and 0.000 / 0.000 for that row, full fine-tuning 0.732 / 0.704
   and 0.732 / 0.635, and LR-PRIOR (experiment 67 layout) 0.851 / 0.930 / 0.943, so the ordering
   holds in the Table D2 layout. In this script's own extra frozen + LR-PRIOR row (experiment 66
   layout) LR-PRIOR fell slightly below full fine-tuning in 1+1 (0.682 / 0.696 vs. 0.732) and stayed
   above it in 2+2.
3. **Three GPU logistic-regression solvers** are used in the original code (Newton-IRLS with
   10 or 9 iterations and different intercept penalties, and L-BFGS). They are kept separately in
   `lab2field/linear.py` so the paper's numbers are reproduced; they agree to about the third decimal.
4. **Silent CPU fallback in the original code**: `panns_inference` selects the CPU for any device string
   other than exactly `'cuda'`, and several original scripts used `cuda if available else cpu`. The
   repository requires the GPU explicitly and checks that PANNs runs on it.
5. **Archive data set**: the original window cache also contained an archive data set of unknown
   provenance (`dataset_YAMnet`), never used in the paper. It is left out here; because it came last
   in the recording list, leaving it out does not change any other row.
6. **LR-PRIOR solver** (found in the independent re-run, December 2026): the undamped Newton-IRLS
   step diverged on every LR-PRIOR fit (intercept ~2.8e4, AUC 0.5). The saved LR-PRIOR values of
   experiment 66 equal the converged L-BFGS-B values of experiments 61-63 to four decimals
   (0.8512 / 0.9266 / 0.9365), so `linear.fit_logistic(prior=...)` now uses the same L-BFGS-B solver.
   A second re-run on the original RTX 4050 showed that the converged solution still moved in the third
   decimal (0.836 / 0.915 / 0.931) when the lab prior came from the float32 Newton head. The PANNs
   scripts (Table D2, noise-logger Table 6, pure-night control) now use `linear.PannsLabPrior`, the
   experiment 61-63 numerics (sklearn float64 lab head, L-BFGS-B with maxiter 500). With it every PANNs
   LR-PRIOR value of the paper is reproduced to four decimals: D2 0.8512 / 0.9266 / 0.9365; noise
   logger 0.635 / 0.7778 / 0.000; pure night 1.000 (accuracy 0.950 / 1.000). Only the all-stations
   noise-logger accuracy at 0.5 differs (0.533 vs. 0.500).
7. **HybridLeakDetector head (Section 4.1)**: with the saved feature files the site AUC (0.150) is
   reproduced exactly, but window AUC and accuracy differ slightly (0.2046 vs 0.2053; one site crosses
   the 0.5 threshold), most likely an xgboost version difference. Retraining the network (step 10)
   gives 0.125 (0.000-0.325) on an RTX 4060 and 0.163 (0.000-0.400) on the original RTX 4050.
8. **Hydrophone ResNet (Table 5, "LeakNet hydrophone branch")**: retraining changes the field AUC.
   The original RTX 4050 re-run gave 0.750 (the paper's value; XGBoost head 0.750 vs. 0.663), the
   RTX 4060 re-run 0.900 (0.825), which exceeds the sampling-rate rule (0.850). The 8092 Hz AUC stays
   weak in every run (0.167-0.667), so the device confound remains.
