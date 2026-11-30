"""Scalar metrics for the WISDM Smartphone and Smartwatch Activity and Biometrics
dataset (UCI ML Repository, Weiss et al. 2019), in the common long format shared by
every dataset of this repository.

Expected layout (after extracting the zip, see download.py):
    data/wisdm/wisdm-dataset/raw/{phone,watch}/{accel,gyro}/data_<subjectID>_{accel,gyro}_{phone,watch}.txt

Every file is text without header, one row per sample, comma-separated fields and each
row terminated by ';':
    subjectID,activityCode,timestamp(ns),x,y,z;
51 subjects (ids 1600-1650) x 2 devices (phone, watch) x 2 sensors (accel, gyro) = 204
files. Every subject performed each of the 18 activities (see activity_key.txt) for
3 consecutive minutes sampled at 20 Hz: inside the file of a given device/sensor the
18 activities therefore form 18 contiguous, non-repeated blocks.

An "execution" is a contiguous block of rows with the same activity code. The four
files of a subject (phone_accel, phone_gyro, watch_accel, watch_gyro) are not
different sessions but four sensors recording the SAME physical session in parallel,
so the execution index is the ordinal occurrence of the activity WITHIN EACH FILE
(first time that activity code appears in that file = execution 1, etc.). Since every
subject normally performs each activity once, it is almost always 1, but the logic
stays correct for a rare repetition, as long as the order of the repeated blocks is
consistent across the four sensors.

Note: a few subject/activity pairs are missing one or two whole device/sensor files in
the raw release; those executions get NaN features after the wide pivot and are
dropped by the analysis (about 1.4% of executions).

Usage:
    python datasets/wisdm/extract.py
        -> reads data/wisdm/wisdm-dataset/raw, writes results/wisdm/scalar_metrics.csv

    python datasets/wisdm/extract.py --dataset /path/to/raw --out out.csv
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
NAME = "wisdm"

DEVICES = ("phone", "watch")
SENSORS = ("accel", "gyro")
AXES = ("x", "y", "z")

ACTIVITY_MAP = {
    "A": "walking", "B": "jogging", "C": "stairs", "D": "sitting",
    "E": "standing", "F": "typing", "G": "brushingTeeth", "H": "eatingSoup",
    "I": "eatingChips", "J": "eatingPasta", "K": "drinking",
    "L": "eatingSandwich", "M": "kickingSoccerBall", "O": "playingCatch",
    "P": "dribblingBasketball", "Q": "writing", "R": "clapping",
    "S": "foldingClothes",
}

RAW_COLUMNS = ["subject", "activity", "timestamp", "x", "y", "z"]
FILENAME_RE = re.compile(r"data_(\d+)_(accel|gyro)_(phone|watch)\.txt$")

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


def read_raw(path: Path) -> pd.DataFrame:
    """Read one WISDM .txt file: subject,activity,timestamp,x,y,z; per row, no header."""
    df = pd.read_csv(
        path, header=None, names=RAW_COLUMNS, dtype=str,
        engine="python", on_bad_lines="skip",
    )
    df["z"] = df["z"].astype(str).str.rstrip(";")
    for col in ("timestamp", "x", "y", "z"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df[df["activity"].notna() & df["timestamp"].notna()].reset_index(drop=True)
    return df


def process_file(device: str, sensor: str, path: Path) -> list[dict]:
    df = read_raw(path)
    if df.empty:
        print(f"[warn] no valid row in {path.name}", file=sys.stderr)
        return []

    block_id = (df["activity"] != df["activity"].shift()).cumsum()
    rows: list[dict] = []
    occurrence: dict[str, int] = {}
    for _, block in df.groupby(block_id, sort=True):
        act_code = str(block["activity"].iloc[0])
        occurrence[act_code] = occurrence.get(act_code, 0) + 1
        execution = occurrence[act_code]
        activity = ACTIVITY_MAP.get(act_code, f"activity{act_code}")

        n_raw = len(block)
        ts = block["timestamp"].to_numpy(dtype=float)
        ts = ts[np.isfinite(ts)]
        duration = float((ts[-1] - ts[0]) / 1e9) if ts.size > 1 else 0.0

        subject = int(block["subject"].iloc[0])
        for axis in AXES:
            series = block[axis].to_numpy(dtype=float)
            metrics = scalar_metrics(series)
            rows.append({
                "user": f"subject{subject}", "source_file": path.name,
                "activity": activity, "execution": execution,
                "sensor": device, "signal": sensor, "axis": axis,
                "column": f"{device}{sensor.capitalize()}{axis.upper()}",
                "n_raw_rows": n_raw, "duration_s": duration,
                **metrics,
            })
    return rows


def find_files(dataset_root: Path) -> dict[str, dict[tuple[str, str], Path]]:
    """Recursively find data_<id>_<sensor>_<device>.txt, grouped by subject id."""
    files_by_subject: dict[str, dict[tuple[str, str], Path]] = {}
    for path in dataset_root.rglob("data_*.txt"):
        m = FILENAME_RE.match(path.name)
        if not m:
            continue
        subject_id, sensor, device = m.groups()
        files_by_subject.setdefault(subject_id, {})[(device, sensor)] = path
    return files_by_subject


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--dataset", type=Path, default=REPO_ROOT / "data" / NAME / "wisdm-dataset" / "raw",
        help="'raw' folder of the extracted WISDM dataset (searched recursively for data_*.txt)",
    )
    parser.add_argument(
        "--out", type=Path, default=REPO_ROOT / "results" / NAME / "scalar_metrics.csv",
        help="output CSV in long format",
    )
    args = parser.parse_args()

    if not args.dataset.is_dir():
        print(f"[error] dataset not found: {args.dataset}", file=sys.stderr)
        return 1

    files_by_subject = find_files(args.dataset)
    if not files_by_subject:
        print(f"[error] no data_*.txt file found under {args.dataset}", file=sys.stderr)
        return 1

    expected = [(d, s) for d in DEVICES for s in SENSORS]
    rows: list[dict] = []
    for subject_id in sorted(files_by_subject):
        files = files_by_subject[subject_id]
        missing = [ds for ds in expected if ds not in files]
        if missing:
            print(f"[warn] subject{subject_id}: missing files for {missing}", file=sys.stderr)
        for device, sensor in expected:
            path = files.get((device, sensor))
            if path is not None:
                rows.extend(process_file(device, sensor, path))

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
