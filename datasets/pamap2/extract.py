"""Scalar metrics for the PAMAP2 dataset (UCI ML Repository, Physical Activity
Monitoring), in the common long format shared by every dataset of this repository.

Expected layout (after extracting the zip, see download.py):
    data/pamap2/**/Protocol/subject<ID>.dat
    data/pamap2/**/Optional/subject<ID>.dat   (optional, only some subjects)
The path is searched recursively (--dataset), so the exact name of the root folder
created by the zip does not matter.

Every .dat file is space-separated text, 54 positional columns, no header:
    1  timestamp (s)
    2  activityID
    3  heart rate (bpm, sampled at ~9 Hz -> many NaNs compared with the 100 Hz IMUs)
    4-20, 21-37, 38-54  IMU hand / chest / ankle (17 columns each):
        temperature, acc 16g (x,y,z), acc 6g (x,y,z), gyroscope (x,y,z),
        magnetometer (x,y,z), orientation (4 columns, INVALID for this data
        collection according to the UCI documentation: dropped).

An "execution" is a contiguous block of rows with the same activityID inside the same
subject/session file (Protocol or Optional). The dataset has no explicit execution
counter, so the index is assigned here. activityID=0 ("other", transitions between
activities) is excluded by default (--include-other to keep it).

NaNs (wireless sensor dropouts, lower sampling rate of the heart rate) are already
encoded as "NaN" in the source file and are handled by scalar_metrics() below (counted
in n_valid/n_nan). No angle unwrapping: no PAMAP2 signal is a wrapping angle in degrees.

Usage:
    python datasets/pamap2/extract.py
        -> reads data/pamap2/, writes results/pamap2/scalar_metrics.csv

    python datasets/pamap2/extract.py --dataset /path/to/PAMAP2_Dataset --out out.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
NAME = "pamap2"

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
        "n_samples": n_total,
        "n_valid": n_valid,
        "n_nan": n_total - n_valid,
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


LOCATIONS = ("hand", "chest", "ankle")
VECTOR_SIGNALS = ("acc16", "acc6", "gyro", "mag")
AXES = ("x", "y", "z")

OTHER_ACTIVITY_ID = 0
ACTIVITY_MAP = {
    0: "other", 1: "lying", 2: "sitting", 3: "standing", 4: "walking",
    5: "running", 6: "cycling", 7: "nordicWalking", 9: "watchingTV",
    10: "computerWork", 11: "carDriving", 12: "ascendingStairs",
    13: "descendingStairs", 16: "vacuumCleaning", 17: "ironing",
    18: "foldingLaundry", 19: "houseCleaning", 20: "playingSoccer",
    24: "ropeJumping",
}


def _build_column_names() -> list[str]:
    """Positional names of the 54 columns of the .dat format (the file has no header)."""
    names = ["timestamp", "activity_id", "heartRate"]
    for loc in LOCATIONS:
        names += [
            f"{loc}_temperature",
            f"{loc}_acc16_x", f"{loc}_acc16_y", f"{loc}_acc16_z",
            f"{loc}_acc6_x", f"{loc}_acc6_y", f"{loc}_acc6_z",
            f"{loc}_gyro_x", f"{loc}_gyro_y", f"{loc}_gyro_z",
            f"{loc}_mag_x", f"{loc}_mag_y", f"{loc}_mag_z",
            f"{loc}_orient1", f"{loc}_orient2", f"{loc}_orient3", f"{loc}_orient4",
        ]
    assert len(names) == 54
    return names


COLUMN_NAMES = _build_column_names()


def read_dat(path: Path) -> pd.DataFrame:
    """Read one PAMAP2 .dat file (space-separated, no header, positional columns)."""
    df = pd.read_csv(path, sep=r"\s+", header=None, names=COLUMN_NAMES, na_values=["NaN"])
    df["activity_id"] = pd.to_numeric(df["activity_id"], errors="coerce")
    df = df[df["activity_id"].notna()].reset_index(drop=True)
    df["activity_id"] = df["activity_id"].astype(int)
    return df


def _metrics_rows_for_block(user: str, source_file: str, activity: str, execution: int,
                             block: pd.DataFrame) -> list[dict]:
    n_raw = len(block)
    ts = block["timestamp"].to_numpy(dtype=float)
    ts = ts[np.isfinite(ts)]
    duration = float(ts[-1] - ts[0]) if ts.size > 1 else 0.0

    rows: list[dict] = []
    for loc in LOCATIONS:
        for sig in VECTOR_SIGNALS:
            for axis in AXES:
                col = f"{loc}_{sig}_{axis}"
                series = block[col].to_numpy(dtype=float)
                metrics = scalar_metrics(series)
                rows.append({
                    "user": user, "source_file": source_file,
                    "activity": activity, "execution": execution,
                    "sensor": loc, "signal": sig, "axis": axis,
                    "column": f"{loc}{sig.capitalize()}{axis.upper()}",
                    "n_raw_rows": n_raw, "duration_s": duration,
                    **metrics,
                })

        col = f"{loc}_temperature"
        series = block[col].to_numpy(dtype=float)
        metrics = scalar_metrics(series)
        rows.append({
            "user": user, "source_file": source_file,
            "activity": activity, "execution": execution,
            "sensor": loc, "signal": "temperature", "axis": "value",
            "column": f"{loc}Temperature",
            "n_raw_rows": n_raw, "duration_s": duration,
            **metrics,
        })

    series = block["heartRate"].to_numpy(dtype=float)
    metrics = scalar_metrics(series)
    rows.append({
        "user": user, "source_file": source_file,
        "activity": activity, "execution": execution,
        "sensor": "global", "signal": "heartRate", "axis": "value",
        "column": "heartRate",
        "n_raw_rows": n_raw, "duration_s": duration,
        **metrics,
    })
    return rows


def process_user(user: str, dat_paths: list[Path], include_other: bool) -> list[dict]:
    """Process every file (Protocol + Optional) of one subject.

    The execution counter is shared across the files of the same subject (it does not
    restart at 1 for each file): otherwise a subject with both Protocol/subjectXXX.dat
    and Optional/subjectXXX.dat could produce two blocks with the same
    (user, execution, activity) triple, which the long -> wide pivot (indexed on
    user + execution + activity) would silently merge into one row instead of keeping
    two distinct executions.
    """
    rows: list[dict] = []
    exec_counter = 0
    for dat_path in dat_paths:
        df = read_dat(dat_path)
        source_file = f"{dat_path.parent.name}/{dat_path.name}"
        if df.empty:
            print(f"[warn] no valid row in {source_file}", file=sys.stderr)
            continue

        block_id = (df["activity_id"] != df["activity_id"].shift()).cumsum()
        for _, block in df.groupby(block_id, sort=True):
            act_id = int(block["activity_id"].iloc[0])
            if act_id == OTHER_ACTIVITY_ID and not include_other:
                continue
            exec_counter += 1
            activity = ACTIVITY_MAP.get(act_id, f"activity{act_id}")
            rows.extend(_metrics_rows_for_block(user, source_file, activity, exec_counter, block))

    if exec_counter == 0:
        print(f"[warn] no execution for {user}", file=sys.stderr)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--dataset", type=Path, default=REPO_ROOT / "data" / NAME,
        help="root of the extracted PAMAP2 dataset (searched recursively for subject*.dat)",
    )
    parser.add_argument(
        "--out", type=Path, default=REPO_ROOT / "results" / NAME / "scalar_metrics.csv",
        help="output CSV in long format",
    )
    parser.add_argument(
        "--include-other", action="store_true",
        help="also include activityID=0 (transient/other activities)",
    )
    args = parser.parse_args()

    if not args.dataset.is_dir():
        print(f"[error] dataset not found: {args.dataset}", file=sys.stderr)
        return 1

    dat_files = sorted(args.dataset.rglob("subject*.dat"))
    if not dat_files:
        print(f"[error] no subject*.dat file found under {args.dataset}", file=sys.stderr)
        return 1

    files_by_user: dict[str, list[Path]] = {}
    for dat_path in dat_files:
        files_by_user.setdefault(dat_path.stem, []).append(dat_path)

    rows: list[dict] = []
    for user in sorted(files_by_user):
        rows.extend(process_user(user, files_by_user[user], args.include_other))

    if not rows:
        print("[error] no metric computed", file=sys.stderr)
        return 1

    result = pd.DataFrame(rows)[OUTPUT_COLUMNS]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False)

    n_exec = result[["user", "activity", "execution"]].drop_duplicates().shape[0]
    print(f".dat files: {len(dat_files)}  executions: {n_exec}  rows: {len(result)}")
    print(f"written: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
