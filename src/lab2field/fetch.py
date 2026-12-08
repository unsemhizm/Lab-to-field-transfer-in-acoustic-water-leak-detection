"""Download the two open datasets from Mendeley Data into the layout the code expects.

Installed by pip as a command:

    lab2field-fetch-data                # lab hydrophone zip (64 MB) + Hong Kong field depot (~250 MB, of which
                                        # 229 MB are MEMS files used only by the legacy hybrid model)
    lab2field-fetch-data --legacy       # also lab accelerometer and pressure zips (~1 GB; legacy models only)
    lab2field-fetch-data --dest D:/data # another target folder (then set LAB2FIELD_DATA to it)

It also places the PANNs CNN14 weights (312 MB, Zenodo record 3987831) in ~/panns_data/.

Every file is checked against the SHA-256 hash published by Mendeley; files that are already present and
intact are skipped, so an interrupted download can simply be restarted. Nothing is fetched during
`pip install` itself.

Please cite both datasets when you use them (see README.md).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

from . import paths

API = "https://data.mendeley.com/public-api/datasets"
LAB = dict(id="tbrnp6vrnj", version=1, doi="10.17632/tbrnp6vrnj.1",
           cite="Aghashahi, M., Sela, L., & Banks, M. K. (2023). Data in Brief, 48, 109148.")
FIELD = dict(id="hkn8mxcjyz", version=1, doi="10.17632/hkn8mxcjyz.1",
             cite="Tijani, I. A., et al. (2022). Mendeley Data, V1.")
LAB_ZIPS = ["Hydrophone.zip"]
LEGACY_ZIPS = ["Accelerometer.zip", "Dynamic Pressure Sensor.zip"]
# Folder under raw/lab/ that each zip is unpacked into. Every zip has its own name as top folder; the
# file paths in split_info.csv expect it one level deeper for the hydrophone and pressure data
# (raw/lab/Hydrophone/Hydrophone/...) but not for the accelerometer data (raw/lab/Accelerometer/...).
UNPACK_INTO = {"Hydrophone.zip": "Hydrophone", "Dynamic Pressure Sensor.zip": "Dynamic Pressure Sensor", "Accelerometer.zip": ""}
HEADERS = {"User-Agent": "lab2field-data-fetcher/1.0"}


def _get_json(url: str):
    with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=60) as r:
        return json.load(r)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _download(url: str, target: Path, sha256: str, size: int) -> str:
    """Download to target (via a .part file) and verify the hash. Returns 'kept', 'downloaded'."""
    if target.exists() and target.stat().st_size == size and _sha256(target) == sha256:
        return "kept"
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=600) as r, open(part, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)
    if _sha256(part) != sha256:
        part.unlink()
        raise SystemExit(f"checksum mismatch for {target.name}; please run the command again")
    part.replace(target)
    return "downloaded"


def _files_in(dataset: dict, folder_id: str = "root"):
    return _get_json(f"{API}/{dataset['id']}/files?folder_id={folder_id}&version={dataset['version']}")


def fetch_field(dest: Path) -> None:
    """Hong Kong depot: every file, keeping the depot's folder structure under raw/field/<field folder>."""
    folders = _get_json(f"{API}/{FIELD['id']}/folders/{FIELD['version']}")
    by_id = {f["id"]: f for f in folders}

    def rel(folder):
        parent = by_id.get(folder.get("parent_id"))
        return (rel(parent) / folder["name"]) if parent else Path(folder["name"])

    root = dest / "raw" / "field" / paths.FIELD_RAW.name
    counts = {"kept": 0, "downloaded": 0}
    for folder in folders:
        for f in _files_in(FIELD, folder["id"]):
            c = f["content_details"]
            counts[_download(c["download_url"], root / rel(folder) / f["filename"], c["sha256_hash"], c["size"])] += 1
    print(f"field depot: {counts['downloaded']} downloaded, {counts['kept']} already present -> {root}")


def fetch_lab(dest: Path, zips: list[str]) -> None:
    """Lab test bed: the published zip files, unpacked so that the paths in split_info.csv resolve."""
    root = dest / "raw" / "lab"
    listing = {f["filename"]: f for f in _files_in(LAB)}
    for name in zips:
        c = listing[name]["content_details"]
        archive = root / "_downloads" / name
        state = _download(c["download_url"], archive, c["sha256_hash"], c["size"])
        target = root / UNPACK_INTO[name]
        marker = root / "_downloads" / (name + ".extracted")
        if state == "downloaded" or not marker.exists():
            with zipfile.ZipFile(archive) as z:
                z.extractall(target)
            marker.write_text(c["sha256_hash"])
        print(f"lab {name}: {state}, unpacked -> {target}")


PANNS_DIR = Path.home() / "panns_data"          # where panns_inference looks for its files
PANNS_FILES = [
    ("Cnn14_mAP=0.431.pth", "https://zenodo.org/api/records/3987831/files/Cnn14_mAP=0.431.pth/content",
     "md5", "541141fa2ee191a88f24a3219fff024e"),
    ("class_labels_indices.csv", "http://storage.googleapis.com/us_audioset/youtube_corpus/v1/csv/class_labels_indices.csv",
     "sha256", "cdd1049833c4b86127c2773ac0d14a2754b6a6d0d1798002ed5c66e699708429"),
]


def _hash(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch_panns() -> None:
    """PANNs CNN14 weights (Kong et al., 2020) and AudioSet labels. panns_inference would fetch them with
    `wget`, which is missing on Windows; downloading them here makes that step unnecessary."""
    for name, url, algo, digest in PANNS_FILES:
        target = PANNS_DIR / name
        if target.exists() and _hash(target, algo) == digest:
            print(f"PANNs {name}: kept")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(name + ".part")
        with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=600) as r, open(part, "wb") as f:
            shutil.copyfileobj(r, f, length=1 << 20)
        if _hash(part, algo) != digest:
            part.unlink()
            raise SystemExit(f"checksum mismatch for {name}; please run the command again")
        part.replace(target)
        print(f"PANNs {name}: downloaded -> {target}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Download the lab and field datasets from Mendeley Data.")
    ap.add_argument("--dest", type=Path, default=paths.DATA_DIR, help="data folder (default: LAB2FIELD_DATA or <repo>/data)")
    ap.add_argument("--legacy", action="store_true", help="also the lab accelerometer and pressure data (legacy models)")
    ap.add_argument("--only", choices=["lab", "field", "panns"], help="fetch one item only")
    args = ap.parse_args(argv)
    try:
        if args.only in (None, "lab"):
            fetch_lab(args.dest, LAB_ZIPS + (LEGACY_ZIPS if args.legacy else []))
        if args.only not in ("lab", "panns"):
            fetch_field(args.dest)
        if args.only in (None, "panns"):
            fetch_panns()
    except OSError as e:
        sys.exit(f"download failed ({e}); check the connection and run the command again")
    print("\nPlease cite the datasets:\n  " + LAB["cite"] + f" https://doi.org/{LAB['doi']}\n  "
          + FIELD["cite"] + f" https://doi.org/{FIELD['doi']}")
    if args.dest != paths.DATA_DIR:
        print(f"\nSet LAB2FIELD_DATA={args.dest} so the scripts find the data.")
    print("\nNote: data/processed (LeakNet lab spectrograms) is not on Mendeley; see data/README.md.")


if __name__ == "__main__":
    main()
