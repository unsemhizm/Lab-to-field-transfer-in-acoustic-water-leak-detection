"""Run the whole pipeline in dependency order.

    python scripts/run_all.py                  # everything (about 5-6 h on a laptop RTX 4050 + 8 CPU cores)
    python scripts/run_all.py --keep-going     # do not stop at a failed step; report all failures at the end
    python scripts/run_all.py --from 06        # resume at a step
    python scripts/run_all.py --only 21 22     # selected steps
    python scripts/run_all.py --list           # show the steps (step 00 downloads the data)

Each step runs as a separate process. Its complete console output is written to
results/runs/logs/<id>_<name>.log, and results/runs/run_summary.csv records status and runtime of
every step (ok / failed / skipped); rows of earlier partial runs are kept and a re-run step replaces its row. Steps whose inputs cannot exist are skipped with the reason:
the LeakNet and HybridLeakDetector steps need data/processed/, which is not on Mendeley.
GPU steps stop immediately if CUDA is unavailable (no silent CPU fallback).
"""
import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lab2field import paths  # noqa: E402

# (id, script, extra args, device, approximate runtime, required input)
STEPS = [
    ("00", "-m lab2field.fetch", [], "network", "10 min", None),
    ("01", "pipeline/01_windows.py", [], "CPU", "5 min", None),
    ("02", "pipeline/02_embeddings.py", ["--ast"], "GPU", "15 min", None),
    ("03", "pipeline/03_channel_copies.py", [], "GPU", "60 min", None),
    ("04", "pipeline/04_field_bank.py", [], "GPU+CPU", "25 min", None),
    ("05", "pipeline/05_noise_logger_and_lab_features.py", [], "GPU+CPU", "7 min", None),
    ("06", "experiments/01_data_audit/dataset_counts.py", [], "CPU", "<1 min", None),
    ("07", "experiments/01_data_audit/noise_logger_metadata_rule.py", [], "CPU", "1 min", None),
    ("08", "legacy/leaknet_loeo.py", ["--repeat", "1"], "GPU", "75 min", "processed"),
    ("09", "legacy/leaknet_loeo.py", ["--repeat", "2"], "GPU", "75 min", "processed"),
    ("10", "legacy/hybrid/run14_hybrid_field_test.py", [], "GPU", "20 min", "processed"),
    ("11", "experiments/02_lab_to_field/hybrid_branch_transfer.py", [], "CPU", "1 min", None),
    ("12", "experiments/02_lab_to_field/hydrophone_resnet_transfer.py", [], "GPU", "10 min", "processed"),
    ("13", "experiments/05_adaptation/fewshot_backbones.py", [], "GPU", "30 min", None),
    ("14", "experiments/02_lab_to_field/common_band_resnet.py", [], "GPU", "25 min", None),
    ("15", "experiments/02_lab_to_field/panns_c_sensitivity.py", [], "GPU", "1 min", None),
    ("16", "experiments/03_shortcut_diagnostics/embedding_probes.py", [], "CPU", "3 min", None),
    ("17", "experiments/03_shortcut_diagnostics/spectral_profiles.py", [], "CPU", "1 min", None),
    ("18", "experiments/03_shortcut_diagnostics/recording_time_controls.py", [], "GPU", "1 min", None),
    ("19", "experiments/03_shortcut_diagnostics/channel_injection.py", [], "CPU", "20 min", None),
    ("20", "experiments/03_shortcut_diagnostics/channel_mitigation.py", [], "CPU", "60 min", None),
    ("21", "experiments/03_shortcut_diagnostics/channel_out_of_family.py", [], "CPU", "40 min", None),
    ("22", "experiments/03_shortcut_diagnostics/channel_strength.py", [], "CPU", "60 min", None),
    ("23", "experiments/04_split_ladder/split_ladder.py", [], "GPU", "15 min", None),
    ("24", "experiments/05_adaptation/unlabeled_methods.py", [], "GPU", "1 min", None),
    ("25", "experiments/05_adaptation/noise_logger_material.py", [], "GPU", "2 min", None),
    ("26", "experiments/05_adaptation/fewshot_panns.py", [], "CPU", "10 min", None),
    ("27", "experiments/05_adaptation/fewshot_paired_splits.py", [], "CPU", "<1 min", None),
    ("28", "experiments/05_adaptation/nested_loso.py", [], "CPU", "90 min", None),
    ("29", "experiments/06_appendix/channel_aug_sklearn.py", [], "CPU", "2 min", None),
    ("30", "experiments/06_appendix/zero_shot_embeddings.py", [], "CPU", "10 min", None),
    ("31", "experiments/06_appendix/frequency_ablation.py", [], "GPU", "10 min", None),
    ("32", "experiments/06_appendix/permutation_sanity.py", [], "CPU", "15 min", None),
    ("33", "experiments/02_lab_to_field/unit_level_cis.py", [], "CPU", "1 min", None),
    ("34", "figures/make_figures.py", ["--source", "runs"], "CPU", "1 min", None),
    ("35", "scripts/compare_to_reference.py", [], "CPU", "<1 min", None),
]


def missing_input(requirement):
    if requirement == "processed" and not any(paths.LAB_SPECTROGRAMS.glob("*.npy")):
        return f"{paths.LAB_SPECTROGRAMS} has no .npy files (LeakNet lab spectrograms; not on Mendeley)"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", help="first step id")
    ap.add_argument("--only", nargs="*", help="step ids to run")
    ap.add_argument("--keep-going", action="store_true", help="continue after a failed step")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    if args.list:
        for sid, script, extra, dev, rt, req in STEPS:
            print(f"{sid}  {dev:8s} {rt:>8s}  {script} {' '.join(extra)}" + (f"   [needs {req}]" if req else ""))
        return

    logs = paths.RESULTS_DIR / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    summary_path = paths.RESULTS_DIR / "run_summary.csv"
    previous = {}                                   # keep the rows of earlier (partial) runs
    if summary_path.exists():
        with open(summary_path, newline="", encoding="utf-8") as fh:
            previous = {r["step"]: r for r in csv.DictReader(fh)}
    rows = []

    def write_summary():
        merged = {**previous, **{r["step"]: r for r in rows}}
        with open(summary_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["step", "script", "status", "minutes", "log", "note"])
            w.writeheader()
            w.writerows(merged[k] for k in sorted(merged))
    started = args.start is None
    for sid, script, extra, dev, rt, req in STEPS:
        started = started or sid == args.start
        if not started or (args.only and sid not in args.only):
            continue
        name = Path(script.split()[-1]).stem.replace(".", "_")
        log = logs / f"{sid}_{name}.log"
        reason = missing_input(req)
        if reason:
            print(f"\n=== step {sid} SKIPPED: {reason}", flush=True)
            rows.append(dict(step=sid, script=script, status="skipped", minutes=0, log="", note=reason))
            continue
        print(f"\n=== step {sid} [{dev}, ~{rt}] {script} {' '.join(extra)}  (log: {log})", flush=True)
        cmd = [sys.executable, *script.split()] if script.startswith("-m ") else [sys.executable, str(ROOT / script)]
        t0 = time.time()
        with open(log, "w", encoding="utf-8") as fh:
            proc = subprocess.Popen([*cmd, *extra], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, encoding="utf-8", errors="replace")
            for line in proc.stdout:
                sys.stdout.write(line)
                fh.write(line)
            code = proc.wait()
        minutes = round((time.time() - t0) / 60, 1)
        status = "ok" if code == 0 else "failed"
        rows.append(dict(step=sid, script=script, status=status, minutes=minutes, log=str(log.relative_to(ROOT)) if log.is_relative_to(ROOT) else str(log),
                         note="" if code == 0 else f"exit code {code}; see the log"))
        print(f"=== step {sid} {status} in {minutes} min", flush=True)
        write_summary()
        if code and not args.keep_going:
            sys.exit(f"step {sid} failed ({script}); fix it and resume with --from {sid}, or use --keep-going")
    write_summary()
    print("\nsummary:", summary_path)
    for r in rows:
        print(f"  {r['step']}  {r['status']:8s} {r['minutes']:>6} min  {r['script']}  {r['note']}")


if __name__ == "__main__":
    main()
