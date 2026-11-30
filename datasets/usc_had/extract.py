"""Scalar metrics for USC-HAD (USC Human Activity Dataset, Zhang & Sawchuk 2012,
https://sipi.usc.edu/had/), in the common long format shared by every dataset of this
repository.

Expected layout (after extracting the zip, see download.py):
    data/usc_had/SubjectN/a<M>t<T>.mat   (M = activity number 1-12, T = trial number 1-5)
14 subjects x 12 activities x 5 trials = 840 .mat files.

Unlike the other datasets, every .mat file IS already a single, isolated execution
(one trial = one performance of an activity): no block detection on continuous series
is needed, each file is read and its metrics computed directly.

IMPORTANT -- subject/activity/trial are taken from the file PATH (folder "SubjectN" +
file name "a<M>t<T>.mat"), NOT from the corresponding fields inside the .mat
(subject/activity_number/trial). The internal metadata turned out to be unreliable:
  - Subject13/a11t4.mat has the field spelled 'activity_numbr' (typo) instead of
    'activity_number'.
  - In at least 3 pairs of files the same subject declares the same internal 'trial'
    for different files (e.g. Subject14/a2t2.mat and Subject14/a3t2.mat BOTH declare
    trial=2; the second even declares activity_number=2 although its file name clearly
    says activity 3). Trusting the internal fields would merge two distinct executions
    into one (the wide pivot would silently average them) or assign the wrong activity.
    File name and folder are unique across all 840 files (no collisions).
sensor_readings is still read from the file content.

Every .mat file contains sensor_readings: an (n_samples, 6) matrix with acc_x, acc_y,
acc_z (g, +-6 g) and gyro_x, gyro_y, gyro_z (dps, +-500 dps). There is no timestamp
column: the sampling rate (100 Hz) is stated once in the dataset Readme.txt (Section 1,
Device Configuration) and assumed constant. The sensor sits in a single fixed position
("front-right-hip") for every file.

Usage:
    python datasets/usc_had/extract.py
        -> reads data/usc_had/, writes results/usc_had/scalar_metrics.csv

    python datasets/usc_had/extract.py --dataset /path/to/USC-HAD --out out.csv
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

REPO_ROOT = Path(__file__).resolve().parents[2]
NAME = "usc_had"

SENSOR = "hip"
SIGNALS = ("acc", "gyro")
AXES = ("x", "y", "z")
SAMPLE_RATE_HZ = 100.0

ACTIVITY_MAP = {
    1: "walkingForward", 2: "walkingLeft", 3: "walkingRight",
    4: "walkingUpstairs", 5: "walkingDownstairs", 6: "runningForward",
    7: "jumpingUp", 8: "sitting", 9: "standing", 10: "sleeping",
    11: "elevatorUp", 12: "elevatorDown",
}

FILENAME_RE = re.compile(r"^a(\d+)t(\d+)\.mat$")
SUBJECT_DIR_RE = re.compile(r"^Subject(\d+)$")

OUTPUT_COLUMNS = [
    "user", "source_file", "activity", "execution", "sensor", "signal", "axis", "column",
    "n_raw_rows", "n_samples", "n_valid", "n_nan", "duration_s",
    "mean", "std", "peak", "rms", "energy",
]


def scalar_metrics(x: np.ndarray) -> dict[str, float | int]:
    """Scalar metrics of a single series, ignoring NaNs."""
    n_total = int(x.size)
    x = x[np.isfinite(x)]
    n_valid = int(x.size)
    out: dict[str, float | int] = {
        "n_samples": n_total, "n_valid": n_valid, "n_nan": n_total - n_valid,
    }
    if n_valid == 0:
        out.update(mean=np.nan, std=np.nan, peak=np.nan, rms=np.nan, energy=np.nan)
        return out

    out["mean"] = float(np.mean(x))
    out["std"] = float(np.std(x, ddof=1)) if n_valid > 1 else np.nan
    out["peak"] = float(np.max(np.abs(x)))
    out["rms"] = float(np.sqrt(np.mean(x**2)))
    out["energy"] = float(np.sum(x**2))
    return out


def process_file(path: Path) -> list[dict]:
    fname_match = FILENAME_RE.match(path.name)
    subj_match = SUBJECT_DIR_RE.match(path.parent.name)
    if not fname_match or not subj_match:
        raise ValueError(f"unexpected file or folder name (not 'SubjectN/a<M>t<T>.mat'): {path}")
    activity_number = int(fname_match.group(1))
    trial = int(fname_match.group(2))
    subject = subj_match.group(1)
    activity = ACTIVITY_MAP.get(activity_number, f"activity{activity_number}")

    mat = loadmat(path)
    readings = np.asarray(mat["sensor_readings"], dtype=float)
    n_raw = readings.shape[0]
    duration = (n_raw - 1) / SAMPLE_RATE_HZ if n_raw > 1 else 0.0

    rows: list[dict] = []
    for sig_idx, sig in enumerate(SIGNALS):
        for axis_idx, axis in enumerate(AXES):
            series = readings[:, sig_idx * 3 + axis_idx]
            metrics = scalar_metrics(series)
            rows.append({
                "user": f"subject{subject}", "source_file": f"{path.parent.name}/{path.name}",
                "activity": activity, "execution": trial,
                "sensor": SENSOR, "signal": sig, "axis": axis,
                "column": f"{SENSOR}{sig.capitalize()}{axis.upper()}",
                "n_raw_rows": n_raw, "duration_s": duration,
                **metrics,
            })
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--dataset", type=Path, default=REPO_ROOT / "data" / NAME,
        help="root of the extracted USC-HAD dataset (searched recursively for *.mat)",
    )
    parser.add_argument(
        "--out", type=Path, default=REPO_ROOT / "results" / NAME / "scalar_metrics.csv",
        help="output CSV in long format",
    )
    args = parser.parse_args()

    if not args.dataset.is_dir():
        print(f"[error] dataset not found: {args.dataset}", file=sys.stderr)
        return 1

    mat_files = sorted(args.dataset.rglob("*.mat"))
    if not mat_files:
        print(f"[error] no .mat file found under {args.dataset}", file=sys.stderr)
        return 1

    rows: list[dict] = []
    for path in mat_files:
        try:
            rows.extend(process_file(path))
        except Exception as exc:
            print(f"[warn] error on {path}: {exc}", file=sys.stderr)

    if not rows:
        print("[error] no metric computed", file=sys.stderr)
        return 1

    result = pd.DataFrame(rows)[OUTPUT_COLUMNS]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False)

    n_users = result["user"].nunique()
    n_exec = result[["user", "activity", "execution"]].drop_duplicates().shape[0]
    print(f"subjects: {n_users}  executions: {n_exec}  rows: {len(result)}  .mat files: {len(mat_files)}")
    print(f"written: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
