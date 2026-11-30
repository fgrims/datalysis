"""Scalar metrics for OPPORTUNITY Activity Recognition (UCI ML Repository,
Roggen/Chavarriaga et al.), in the common long format shared by every dataset of this
repository.

Expected layout (after extracting the zip, see download.py):
    data/opportunity/OpportunityUCIDataset/dataset/S<N>-{Drill,ADL1,ADL2,ADL3,ADL4,ADL5}.dat
4 subjects x 6 sessions (1 Drill + 5 ADL) = 24 space-separated .dat files, 250
positional columns, NO header (see dataset/column_names.txt for the full description;
only a subset is used here, see below).

SCOPE (deliberately reduced from the original 250 columns): this dataset measures body,
objects (cup, knives, plates...) and environment (doors, drawers, fridge, reed switches)
at the same time -- heterogeneous sensor types that cannot be treated uniformly in the
same scalar schema. ONLY the 5 body-worn IMUs are used (BACK, RUA, RLA, LUA, LLA =
Right/Left Upper/Lower Arm), accelerometer + gyroscope + magnetometer channels
(9 columns per IMU). The quaternions of each IMU (4 columns) are excluded, for the same
reason PAMAP2 orientation columns are: they are a derived/fused representation, not a
primary physical measurement. Object sensors, ambient sensors, reed switches and
location tags are excluded entirely (they measure the environment/objects, not the
person). 5 positions x 3 signals x 3 axes = 45 of the 250 columns.

Columns used (1-based indices as in column_names.txt):
    1       MILLISEC (timestamp, ms)
    38-46   IMU BACK: acc(38-40) gyro(41-43) mag(44-46)
    51-59   IMU RUA:  acc(51-53) gyro(54-56) mag(57-59)
    64-72   IMU RLA:  acc(64-66) gyro(67-69) mag(70-72)
    77-85   IMU LUA:  acc(77-79) gyro(80-82) mag(83-85)
    90-98   IMU LLA:  acc(90-92) gyro(93-95) mag(96-98)
    244     Locomotion (activity label: 0 = unlabeled/transition, 1 = Stand,
            2 = Walk, 4 = Sit, 5 = Lie -- 3 is never used, see label_legend.txt)

The Locomotion label is used (not HL_Activity / LL_*_Arm / ML_Both_Arms) because, of
the 6 label taxonomies provided, it is the only one directly analogous to the notion of
"activity" (whole-body posture/locomotion) used for the other datasets: HL_Activity is
too coarse (5 values, about one per ADL session); the LL_*_Arm taxonomies are short
gestures specific to a single arm.

An "execution" is a contiguous block of rows with the same Locomotion value inside the
same session/subject file. Locomotion=0 (no label / transition) is excluded by default
(--include-other to keep it). The execution counter is shared across the 6 sessions of
the same subject, to avoid silent collisions in the long -> wide pivot.

NaNs already in the source file (wireless sensor dropouts, well documented for this
dataset) are handled by scalar_metrics() (counted in n_valid/n_nan). Subject 2's
S2-ADL1.dat has a total body-sensor dropout over its last 33 blocks: those executions
get all-NaN features and are dropped by the analysis (~0.9% of executions).

Usage:
    python datasets/opportunity/extract.py
        -> reads data/opportunity/OpportunityUCIDataset/dataset,
           writes results/opportunity/scalar_metrics.csv

    python datasets/opportunity/extract.py --dataset /path/to/OpportunityUCIDataset/dataset --out out.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
NAME = "opportunity"

MILLISEC_COL = 0  # 0-based (column 1 in column_names.txt)
LOCOMOTION_COL = 243  # 0-based (column 244)
OTHER_LOCOMOTION = 0

# first column (1-based, as in column_names.txt) of the acc(3)+gyro(3)+mag(3) block of
# each IMU; the quaternions (the 4 following columns) are excluded.
LOCATIONS_START_1BASED = {
    "back": 38, "rua": 51, "rla": 64, "lua": 77, "lla": 90,
}
SIGNALS = ("acc", "gyro", "mag")
AXES = ("x", "y", "z")

ACTIVITY_MAP = {1: "stand", 2: "walk", 4: "sit", 5: "lie"}

SESSIONS = ("Drill", "ADL1", "ADL2", "ADL3", "ADL4", "ADL5")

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


def _col_index(location: str, signal: str, axis: str) -> int:
    """0-based column index in the DataFrame (read without header)."""
    start_1based = LOCATIONS_START_1BASED[location]
    signal_offset = {"acc": 0, "gyro": 3, "mag": 6}[signal]
    axis_offset = {"x": 0, "y": 1, "z": 2}[axis]
    return (start_1based - 1) + signal_offset + axis_offset


def read_dat(path: Path) -> pd.DataFrame:
    """Read one OPPORTUNITY .dat file (space-separated, 250 positional columns, no header)."""
    df = pd.read_csv(path, sep=r"\s+", header=None, na_values=["NaN"])
    df[LOCOMOTION_COL] = pd.to_numeric(df[LOCOMOTION_COL], errors="coerce")
    df = df[df[LOCOMOTION_COL].notna()].reset_index(drop=True)
    df[LOCOMOTION_COL] = df[LOCOMOTION_COL].astype(int)
    return df


def process_session(user: str, source_file: str, df: pd.DataFrame, exec_counter: int,
                    include_other: bool) -> tuple[list[dict], int]:
    if df.empty:
        return [], exec_counter

    block_id = (df[LOCOMOTION_COL] != df[LOCOMOTION_COL].shift()).cumsum()
    rows: list[dict] = []
    for _, block in df.groupby(block_id, sort=True):
        label = int(block[LOCOMOTION_COL].iloc[0])
        if label == OTHER_LOCOMOTION and not include_other:
            continue
        exec_counter += 1
        activity = ACTIVITY_MAP.get(label, f"activity{label}")

        n_raw = len(block)
        ts = block[MILLISEC_COL].to_numpy(dtype=float)
        ts = ts[np.isfinite(ts)]
        duration = float((ts[-1] - ts[0]) / 1000.0) if ts.size > 1 else 0.0

        for location in LOCATIONS_START_1BASED:
            for signal in SIGNALS:
                for axis in AXES:
                    col = _col_index(location, signal, axis)
                    series = block[col].to_numpy(dtype=float)
                    metrics = scalar_metrics(series)
                    rows.append({
                        "user": user, "source_file": source_file,
                        "activity": activity, "execution": exec_counter,
                        "sensor": location, "signal": signal, "axis": axis,
                        "column": f"{location}{signal.capitalize()}{axis.upper()}",
                        "n_raw_rows": n_raw, "duration_s": duration,
                        **metrics,
                    })
    return rows, exec_counter


def process_subject(subject_num: str, dat_paths: list[Path], include_other: bool) -> list[dict]:
    rows: list[dict] = []
    exec_counter = 0
    user = f"subject{subject_num}"
    for dat_path in dat_paths:
        df = read_dat(dat_path)
        if df.empty:
            print(f"[warn] no valid row in {dat_path.name}", file=sys.stderr)
            continue
        session_rows, exec_counter = process_session(user, dat_path.name, df, exec_counter, include_other)
        rows.extend(session_rows)

    if exec_counter == 0:
        print(f"[warn] no execution for {user}", file=sys.stderr)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--dataset", type=Path, default=REPO_ROOT / "data" / NAME / "OpportunityUCIDataset" / "dataset",
        help="folder with the S<N>-<session>.dat files of the extracted OPPORTUNITY dataset",
    )
    parser.add_argument(
        "--out", type=Path, default=REPO_ROOT / "results" / NAME / "scalar_metrics.csv",
        help="output CSV in long format",
    )
    parser.add_argument(
        "--include-other", action="store_true",
        help="also include Locomotion=0 (no label / transitions)",
    )
    args = parser.parse_args()

    if not args.dataset.is_dir():
        print(f"[error] dataset not found: {args.dataset}", file=sys.stderr)
        return 1

    files_by_subject: dict[str, list[Path]] = {}
    for session in SESSIONS:
        for path in sorted(args.dataset.glob(f"S*-{session}.dat")):
            subject_num = path.stem.split("-")[0].removeprefix("S")
            files_by_subject.setdefault(subject_num, []).append(path)

    if not files_by_subject:
        print(f"[error] no S<N>-<session>.dat file found under {args.dataset}", file=sys.stderr)
        return 1

    rows: list[dict] = []
    for subject_num in sorted(files_by_subject, key=int):
        rows.extend(process_subject(subject_num, files_by_subject[subject_num], args.include_other))

    if not rows:
        print("[error] no metric computed", file=sys.stderr)
        return 1

    result = pd.DataFrame(rows)[OUTPUT_COLUMNS]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False)

    n_users = result["user"].nunique()
    n_exec = result[["user", "activity", "execution"]].drop_duplicates().shape[0]
    n_files = sum(len(v) for v in files_by_subject.values())
    print(f"subjects: {n_users}  executions: {n_exec}  rows: {len(result)}  .dat files: {n_files}")
    print(f"written: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
