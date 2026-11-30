"""Scalar metrics for the BiMoVE dataset (VR head + controller tracking).

For every <user, activity, execution, sensor, signal, axis> combination it computes
mean, standard deviation, peak, RMS and energy of the signal, and writes them in the
common long format shared by every dataset of this repository.

Expected layout (the dataset is not downloaded automatically, see README.md):
    data/bimove/<user>/<user>_log_<...>.csv

Every CSV has the header
    Index,Timestamp,Activity,LogNumber,<Sensor><Pos|Rot><X|Y|Z> x 18
and contains 5-field marker rows (ACTIVITY_START / ACTIVITY_END) that delimit the
executions; those rows carry no data and are dropped.

An "execution" is a contiguous block of rows with the same (Activity, LogNumber) pair.
defaultActivity is the idle period between activities and is excluded by default
(--include-default to keep it).

Notes on the raw data (checked on the whole dataset):
  - the Rot columns are angles in degrees 0-360 with wraparound: they are unwrapped
    (period 360) before computing the metrics, so that mean and std are not distorted
    by 359 -> 0 jumps. --no-unwrap disables this. Caveat: on the unwrapped angle mean
    and std are correct, but peak (max|x|), rms and energy depend on the accumulated
    turns and are not comparable between executions of different length; for those
    three use --no-unwrap.
  - NaNs appear only in the controller columns (Right*/Left*), never in Head*: they
    are tracking losses. They are ignored sample by sample and counted in the
    n_valid / n_nan columns.
  - sampling is irregular and contains consecutive duplicate rows (same value ~1 ms
    apart). --dedup removes them before computing the metrics.

Usage:
    python datasets/bimove/extract.py
        -> reads data/bimove/, writes results/bimove/scalar_metrics.csv

    python datasets/bimove/extract.py --dataset /path/to/bimove --out out.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
NAME = "bimove"

SENSORS = ("Head", "Right", "Left")
SIGNALS = ("Pos", "Rot")
AXES = ("X", "Y", "Z")

META_COLS = ["Index", "Timestamp", "Activity", "LogNumber"]
DATA_COLS = [f"{s}{sig}{a}" for s in SENSORS for sig in SIGNALS for a in AXES]

DEFAULT_ACTIVITY = "defaultActivity"
MARKERS = ("ACTIVITY_START", "ACTIVITY_END")

OUTPUT_COLUMNS = [
    "user", "source_file", "activity", "execution", "sensor", "signal", "axis", "column",
    "n_raw_rows", "n_samples", "n_valid", "n_nan", "duration_s",
    "mean", "std", "peak", "rms", "energy",
]


def read_log(path: Path) -> pd.DataFrame:
    """Read one log CSV, dropping the marker rows."""
    # Marker rows have 5 fields: the parser pads them with NaN on the right and the
    # marker ends up in the first data column. Read everything as text to recognise
    # them explicitly, then convert.
    df = pd.read_csv(
        path,
        usecols=META_COLS + DATA_COLS,
        dtype=str,
        keep_default_na=False,
        engine="python",
    )
    is_marker = df[DATA_COLS[0]].isin(MARKERS)
    df = df[~is_marker]
    for col in DATA_COLS + ["Timestamp", "LogNumber"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.reset_index(drop=True)


def split_executions(df: pd.DataFrame, include_default: bool) -> list[tuple[str, int, pd.DataFrame]]:
    """Split the log into contiguous (Activity, LogNumber) blocks."""
    if df.empty:
        return []
    key = df["Activity"].astype(str) + "\x00" + df["LogNumber"].astype("Int64").astype(str)
    block_id = (key != key.shift()).cumsum()

    executions = []
    for _, block in df.groupby(block_id, sort=True):
        activity = str(block["Activity"].iloc[0])
        if activity == DEFAULT_ACTIVITY and not include_default:
            continue
        log_number = block["LogNumber"].iloc[0]
        log_number = int(log_number) if pd.notna(log_number) else -1
        executions.append((activity, log_number, block))
    return executions


def drop_consecutive_duplicates(block: pd.DataFrame) -> pd.DataFrame:
    """Drop rows identical (on every data column) to the previous one."""
    values = block[DATA_COLS]
    same = (values == values.shift()) | (values.isna() & values.shift().isna())
    return block[~same.all(axis=1)]


def scalar_metrics(x: np.ndarray, unwrap: bool) -> dict[str, float | int]:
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

    if unwrap:
        x = np.unwrap(x, period=360.0)

    out["mean"] = float(np.mean(x))
    # sample std (ddof=1); undefined with a single sample
    out["std"] = float(np.std(x, ddof=1)) if n_valid > 1 else np.nan
    out["peak"] = float(np.max(np.abs(x)))
    out["rms"] = float(np.sqrt(np.mean(x**2)))
    out["energy"] = float(np.sum(x**2))
    return out


def process_user(user_dir: Path, include_default: bool, dedup: bool, unwrap: bool) -> list[dict]:
    rows: list[dict] = []
    csv_files = sorted(user_dir.glob("*.csv"))
    if not csv_files:
        print(f"[warn] no CSV in {user_dir}", file=sys.stderr)
        return rows

    for csv_path in csv_files:
        df = read_log(csv_path)
        executions = split_executions(df, include_default)
        if not executions:
            print(f"[warn] no execution in {csv_path.name}", file=sys.stderr)
            continue

        for activity, log_number, block in executions:
            n_raw = len(block)
            if dedup:
                block = drop_consecutive_duplicates(block)
            ts = block["Timestamp"].to_numpy(dtype=float)
            ts = ts[np.isfinite(ts)]
            duration = float(ts[-1] - ts[0]) if ts.size > 1 else 0.0

            for sensor in SENSORS:
                for signal in SIGNALS:
                    for axis in AXES:
                        col = f"{sensor}{signal}{axis}"
                        series = block[col].to_numpy(dtype=float)
                        metrics = scalar_metrics(series, unwrap=unwrap and signal == "Rot")
                        rows.append(
                            {
                                "user": user_dir.name,
                                "source_file": csv_path.name,
                                "activity": activity,
                                "execution": log_number,
                                "sensor": sensor,
                                "signal": signal,
                                "axis": axis,
                                "column": col,
                                "n_raw_rows": n_raw,
                                "duration_s": duration,
                                **metrics,
                            }
                        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--dataset", type=Path, default=REPO_ROOT / "data" / NAME,
        help="dataset root, one sub-folder per user (default: data/bimove)",
    )
    parser.add_argument(
        "--out", type=Path, default=REPO_ROOT / "results" / NAME / "scalar_metrics.csv",
        help="output CSV in long format (default: results/bimove/scalar_metrics.csv)",
    )
    parser.add_argument(
        "--include-default", action="store_true",
        help="also include defaultActivity (idle between activities)",
    )
    parser.add_argument(
        "--dedup", action="store_true",
        help="drop consecutive duplicate rows before computing the metrics",
    )
    parser.add_argument(
        "--no-unwrap", dest="unwrap", action="store_false",
        help="do not unwrap the Rot angles (use the raw 0-360 degrees)",
    )
    args = parser.parse_args()

    if not args.dataset.is_dir():
        print(f"[error] dataset not found: {args.dataset}", file=sys.stderr)
        return 1

    user_dirs = sorted(d for d in args.dataset.iterdir() if d.is_dir())
    rows: list[dict] = []
    for user_dir in user_dirs:
        rows.extend(process_user(user_dir, args.include_default, args.dedup, args.unwrap))

    if not rows:
        print("[error] no metric computed", file=sys.stderr)
        return 1

    result = pd.DataFrame(rows)[OUTPUT_COLUMNS]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False)

    n_exec = result[["user", "activity", "execution"]].drop_duplicates().shape[0]
    print(f"users: {len(user_dirs)}  executions: {n_exec}  rows: {len(result)}")
    print(f"written: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
