"""Scalar metrics for the Human Activity Recognition Using Smartphones dataset
(UCI ML Repository, Anguita et al. 2012), in the common long format shared by every
dataset of this repository.

Expected layout (after extracting the zip, see download.py):
    data/uci_har/UCI HAR Dataset/{train,test}/subject_{train,test}.txt
    data/uci_har/UCI HAR Dataset/{train,test}/y_{train,test}.txt
    data/uci_har/UCI HAR Dataset/{train,test}/Inertial Signals/
        {body_acc,body_gyro,total_acc}_{x,y,z}_{train,test}.txt

Unlike the other datasets there is no continuous raw time series here: the dataset only
provides fixed, pre-cut windows (128 samples = 2.56 s at 50 Hz, 50% overlap -> stride of
64 samples), both for the raw signal ("Inertial Signals") and for a vector of 561
precomputed features (X_{train,test}.txt) that is NOT used here, because it is
redundant with the metrics (mean/std/peak/rms/energy) computed the same way as for the
other datasets.

The windows are not shuffled: for each subject they appear in the chronological order
of the original recording (checked on the files: subject ids form contiguous blocks,
and inside each subject block the activity ids form contiguous sub-blocks). An
"execution" is therefore a contiguous block of windows with the same (subject,
activity) pair, and the continuous time series is RECONSTRUCTED by concatenating the
windows of the block (first window whole, then only the 64 new samples of each
following window). The first 64 samples of every window are numerically identical to
the last 64 of the previous one, so concatenating without this de-duplication would
count half of the samples twice and introduce pseudo-replication within an execution.

Every subject appears ONLY in train or in test (split by subject, 21 vs 9 of 30, no
overlap: checked); the two sets are merged into a single table, with source_file
recording the origin (train/test) and the execution counter shared per subject.

One sensor/position (smartphone on the waist) with 3 signals x 3 axes:
    bodyAcc  (body acceleration, g, gravity removed with a low-pass filter)
    bodyGyro (angular velocity, rad/s)
    totalAcc (raw total acceleration, g, includes gravity)
No NaNs in the source signals.

Usage:
    python datasets/uci_har/extract.py
        -> reads "data/uci_har/UCI HAR Dataset", writes results/uci_har/scalar_metrics.csv

    python datasets/uci_har/extract.py --dataset /path/to/UCI_HAR_Dataset --out out.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
NAME = "uci_har"

SENSOR = "phone"
SIGNALS = ("bodyAcc", "bodyGyro", "totalAcc")
SIGNAL_FILE_PREFIX = {"bodyAcc": "body_acc", "bodyGyro": "body_gyro", "totalAcc": "total_acc"}
AXES = ("x", "y", "z")
SPLITS = ("train", "test")

SAMPLE_RATE_HZ = 50.0
WINDOW_LEN = 128
STRIDE = 64  # 50% overlap: every following window brings only 64 new samples

ACTIVITY_MAP = {
    1: "walking", 2: "walkingUpstairs", 3: "walkingDownstairs",
    4: "sitting", 5: "standing", 6: "laying",
}

OUTPUT_COLUMNS = [
    "user", "source_file", "activity", "execution", "sensor", "signal", "axis", "column",
    "n_raw_rows", "n_samples", "n_valid", "n_nan", "duration_s",
    "mean", "std", "peak", "rms", "energy",
]


def scalar_metrics(x: np.ndarray) -> dict[str, float | int]:
    """Scalar metrics of a single series, ignoring NaNs (no unwrap option: no signal
    here is an angle in degrees)."""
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


def load_windows(signal_dir: Path, split: str) -> dict[str, np.ndarray]:
    """Load the 9 signal x axis matrices (n_windows, 128) of one split."""
    out: dict[str, np.ndarray] = {}
    for sig in SIGNALS:
        prefix = SIGNAL_FILE_PREFIX[sig]
        for axis in AXES:
            path = signal_dir / f"{prefix}_{axis}_{split}.txt"
            out[f"{sig}_{axis}"] = np.loadtxt(path)
    return out


def reconstruct_block(windows: np.ndarray) -> np.ndarray:
    """Rebuild the continuous time series from N windows with 50% overlap
    (stride=STRIDE), without duplicating the samples shared by adjacent windows."""
    if windows.shape[0] == 1:
        return windows[0].copy()
    parts = [windows[0]] + [windows[i, STRIDE:] for i in range(1, windows.shape[0])]
    return np.concatenate(parts)


def process_split(root: Path, split: str, exec_counter_by_user: dict[int, int]) -> list[dict]:
    subj_path = root / split / f"subject_{split}.txt"
    y_path = root / split / f"y_{split}.txt"
    signal_dir = root / split / "Inertial Signals"

    subjects = np.loadtxt(subj_path, dtype=int)
    activities = np.loadtxt(y_path, dtype=int)
    signals = load_windows(signal_dir, split)

    n = subjects.shape[0]
    assert activities.shape[0] == n, f"{split}: y ({activities.shape[0]}) != subject ({n})"
    for key, mat in signals.items():
        assert mat.shape[0] == n, f"{split}/{key}: {mat.shape[0]} rows, expected {n}"
        assert mat.shape[1] == WINDOW_LEN, f"{split}/{key}: window of {mat.shape[1]} samples, expected {WINDOW_LEN}"

    rows: list[dict] = []
    i = 0
    while i < n:
        j = i
        while j + 1 < n and subjects[j + 1] == subjects[i] and activities[j + 1] == activities[i]:
            j += 1
        # contiguous block [i, j]: same subject and same activity
        user = int(subjects[i])
        act_id = int(activities[i])
        activity = ACTIVITY_MAP.get(act_id, f"activity{act_id}")
        n_windows = j - i + 1

        exec_counter_by_user[user] = exec_counter_by_user.get(user, 0) + 1
        execution = exec_counter_by_user[user]

        n_samples_reconstructed = WINDOW_LEN + (n_windows - 1) * STRIDE
        duration = (n_samples_reconstructed - 1) / SAMPLE_RATE_HZ

        for sig in SIGNALS:
            for axis in AXES:
                mat = signals[f"{sig}_{axis}"][i:j + 1]
                series = reconstruct_block(mat)
                metrics = scalar_metrics(series)
                rows.append({
                    "user": f"subject{user}", "source_file": split,
                    "activity": activity, "execution": execution,
                    "sensor": SENSOR, "signal": sig, "axis": axis,
                    "column": f"{SENSOR}{sig[0].upper()}{sig[1:]}{axis.upper()}",
                    "n_raw_rows": n_windows, "duration_s": duration,
                    **metrics,
                })
        i = j + 1

    if not rows:
        print(f"[warn] no execution in split {split}", file=sys.stderr)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--dataset", type=Path, default=REPO_ROOT / "data" / NAME / "UCI HAR Dataset",
        help="root of the extracted UCI HAR dataset (contains train/ and test/)",
    )
    parser.add_argument(
        "--out", type=Path, default=REPO_ROOT / "results" / NAME / "scalar_metrics.csv",
        help="output CSV in long format",
    )
    args = parser.parse_args()

    if not args.dataset.is_dir():
        print(f"[error] dataset not found: {args.dataset}", file=sys.stderr)
        return 1

    exec_counter_by_user: dict[int, int] = {}
    rows: list[dict] = []
    for split in SPLITS:
        split_dir = args.dataset / split
        if not split_dir.is_dir():
            print(f"[error] missing split folder: {split_dir}", file=sys.stderr)
            return 1
        rows.extend(process_split(args.dataset, split, exec_counter_by_user))

    if not rows:
        print("[error] no metric computed", file=sys.stderr)
        return 1

    result = pd.DataFrame(rows)[OUTPUT_COLUMNS]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False)

    n_users = result["user"].nunique()
    n_exec = result[["user", "activity", "execution"]].drop_duplicates().shape[0]
    print(f"subjects: {n_users}  executions: {n_exec}  rows: {len(result)}")
    print(f"written: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
