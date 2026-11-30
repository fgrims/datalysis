"""Descriptive summary of an extracted dataset (long format, the common schema written
by datasets/<name>/extract.py): number of users and activities, sensors/signals/axes
used, total executions, executions per user and per user x activity, execution
durations.

<target> can be:
  - the long CSV itself (e.g. results/pamap2/scalar_metrics.csv)
  - a folder containing scalar_metrics.csv (e.g. results/pamap2)
  - a bare dataset name (e.g. pamap2): resolved to results/<name>/scalar_metrics.csv

Usage:
    python tools/summarize_dataset.py pamap2 uci_har wisdm
    python tools/summarize_dataset.py results/pamap2/scalar_metrics.csv --out pamap2_summary.txt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]

pd.set_option("display.max_rows", None)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", None)

MAX_LIST_ITEMS = 30  # longer lists (e.g. users) are truncated when printed


def _resolve_csv(target: str) -> Path:
    path = Path(target)
    if not path.exists() and (REPO_ROOT / "results" / target).is_dir():
        path = REPO_ROOT / "results" / target
    if path.is_dir():
        path = path / "scalar_metrics.csv"
    if not path.is_file():
        raise SystemExit(f"[error] CSV not found: {path}")
    return path


def _fmt_list(values: list, max_items: int = MAX_LIST_ITEMS) -> str:
    values = list(values)
    if len(values) <= max_items:
        return str(values)
    head = values[:5]
    tail = values[-5:]
    return f"[{', '.join(map(str, head))}, ... ({len(values) - 10} more) ..., {', '.join(map(str, tail))}]"


def summarize(csv_path: Path) -> str:
    df = pd.read_csv(csv_path)
    L: list[str] = []
    L.append("=" * 88)
    L.append(f"Dataset: {csv_path}")
    L.append("=" * 88)

    required = {"user", "execution", "activity", "sensor", "signal", "axis", "column", "duration_s"}
    missing_cols = required - set(df.columns)
    if missing_cols:
        L.append(f"[error] columns missing from the expected schema: {sorted(missing_cols)}")
        return "\n".join(L)

    units = df[["user", "execution", "activity", "duration_s"]].drop_duplicates(subset=["user", "execution", "activity"])
    n_users = units["user"].nunique()
    n_activities = units["activity"].nunique()
    n_exec = len(units)

    L.append("")
    L.append("--- Overview ---")
    L.append(f"total rows (long format):          {len(df)}")
    L.append(f"users:                             {n_users}")
    L.append(f"  -> {_fmt_list(sorted(units['user'].unique()))}")
    L.append(f"activities:                        {n_activities}")
    L.append(f"  -> {sorted(units['activity'].unique())}")
    L.append(f"total executions:                  {n_exec}")

    L.append("")
    L.append("--- Sensors / signals / axes ---")
    sensors = sorted(df["sensor"].unique())
    signals = sorted(df["signal"].unique())
    axes = sorted(df["axis"].unique())
    columns = sorted(df["column"].unique())
    L.append(f"sensors (position/device):         {len(sensors)}  -> {sensors}")
    L.append(f"signals (measurement type):        {len(signals)}  -> {signals}")
    L.append(f"axes:                              {len(axes)}  -> {axes}")
    L.append(f"sensor-signal-axis columns:        {len(columns)}  -> {columns}")
    L.append("(number of series per execution; the wide feature count p is this times the 5 "
             "features mean/std/peak/rms/energy)")

    L.append("")
    L.append("--- Executions per user (all activities) ---")
    per_user = units.groupby("user").size()
    L.append(f"min={per_user.min()}  mean={per_user.mean():.2f}  max={per_user.max()}  std={per_user.std():.2f}")
    L.append(per_user.to_string())

    L.append("")
    L.append("--- Executions per user x activity (0 = activity not performed by that user) ---")
    counts = units.groupby(["user", "activity"]).size().unstack(fill_value=0)
    L.append(counts.to_string())

    L.append("")
    L.append(f"--- Per-activity summary (out of {n_users} users) ---")
    long_counts = units.groupby(["user", "activity"]).size().reset_index(name="n_exec")
    per_activity = long_counts.groupby("activity")["n_exec"].agg(["count", "min", "mean", "max", "sum"])
    per_activity = per_activity.rename(columns={"count": "n_users_with_activity"})
    per_activity["n_users_missing"] = n_users - per_activity["n_users_with_activity"]
    L.append(per_activity.to_string())

    L.append("")
    L.append("--- Execution duration (seconds) ---")
    dur = units["duration_s"]
    L.append(f"min={dur.min():.2f}  mean={dur.mean():.2f}  median={dur.median():.2f}  max={dur.max():.2f}")

    L.append("")
    return "\n".join(L)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("targets", nargs="+", help="long CSV(s), folder(s) or dataset name(s)")
    parser.add_argument("--out", type=Path, default=None, help="also save the report to a file (concatenated)")
    args = parser.parse_args()

    reports = [summarize(_resolve_csv(t)) for t in args.targets]
    output = "\n\n".join(reports)
    print(output)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output + "\n", encoding="utf-8")
        print(f"\nAlso saved to: {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
