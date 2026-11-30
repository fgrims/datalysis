"""
Pseudo-replication check: before running any variability analysis, verify
that each row is a genuinely independent observation. A common way this goes
wrong: the raw data is in "long" format, where a single real trial/subject
produces multiple rows (e.g. one row per sensor, per timepoint, per repeated
measurement of the same underlying event). Treating those rows as
independent inflates N and contaminates intra-group variance estimates with
variability that has nothing to do with the grouping variable (e.g. "sensor A
vs sensor B" gets mixed into "intra-activity variability").

The tell-tale sign: group the data by candidate identifier columns (the ones
that should uniquely determine one real trial — e.g. subject + session, or
transaction + item, or patient + visit) plus the group column, and check the
row count per combination. If it's constant (e.g. always exactly 18), that
constant is almost certainly the number of sub-measurements per trial, and
you have pseudo-replication: pivot to wide format (one row per real trial)
before running any of the other analysis scripts.

If row counts per combination vary a lot or are mostly 1, the data is
probably already at the right grain — no pivot needed.

CLI usage:
    python3 detect_replication.py data.csv --id-cols user execution --group-col activity
    python3 detect_replication.py data.csv --id-cols user execution --group-col activity \\
        --pivot-col column --value-cols mean std peak rms energy --output wide.csv
"""

import argparse
import pandas as pd


def check_replication(df: pd.DataFrame, id_cols: list, group_col: str) -> dict:
    counts = df.groupby(id_cols + [group_col]).size()
    return {
        "n_rows_total": len(df),
        "n_unique_units": len(counts),
        "rows_per_unit_min": int(counts.min()),
        "rows_per_unit_max": int(counts.max()),
        "rows_per_unit_is_constant": counts.nunique() == 1,
        "rows_per_unit_constant_value": int(counts.iloc[0]) if counts.nunique() == 1 else None,
    }


def pivot_long_to_wide(df: pd.DataFrame, id_cols: list, group_col: str,
                        pivot_col: str, value_cols: list) -> tuple:
    """One row per (id_cols + group_col) combination; columns become
    <pivot_value>_<value_col>, e.g. 'HeadPosX_mean'. Returns (wide_df, feature_cols)."""
    idx = id_cols + [group_col]
    wide = df.pivot_table(index=idx, columns=pivot_col, values=value_cols)
    wide.columns = [f"{piv}_{val}" for val, piv in wide.columns]
    wide = wide.reset_index()
    feature_cols = [c for c in wide.columns if c not in idx]
    return wide, feature_cols


def main():
    parser = argparse.ArgumentParser(description="Detect pseudo-replication and optionally pivot to wide format.")
    parser.add_argument("csv_path")
    parser.add_argument("--id-cols", nargs="+", required=True,
                         help="Columns that, together with --group-col, should uniquely identify one real trial.")
    parser.add_argument("--group-col", required=True)
    parser.add_argument("--pivot-col", default=None,
                         help="Column whose distinct values become new feature columns (e.g. sensor/axis name).")
    parser.add_argument("--value-cols", nargs="+", default=None,
                         help="Numeric columns to spread across the pivoted feature columns.")
    parser.add_argument("--output", default=None, help="Where to save the wide CSV (only if pivoting).")
    args = parser.parse_args()

    df = pd.read_csv(args.csv_path)
    diag = check_replication(df, args.id_cols, args.group_col)

    print(f"Total rows: {diag['n_rows_total']}")
    print(f"Unique units (by {args.id_cols + [args.group_col]}): {diag['n_unique_units']}")
    print(f"Rows per unit: min={diag['rows_per_unit_min']}, max={diag['rows_per_unit_max']}")
    if diag["rows_per_unit_is_constant"]:
        print(f"Rows per unit is CONSTANT at {diag['rows_per_unit_constant_value']} "
              f"-> likely pseudo-replication. Pivot to wide format before analysis.")
    else:
        print("Rows per unit varies -> probably not simple pseudo-replication; inspect manually.")

    if args.pivot_col and args.value_cols:
        wide, feature_cols = pivot_long_to_wide(df, args.id_cols, args.group_col, args.pivot_col, args.value_cols)
        print(f"\nPivoted to wide format: {len(wide)} rows, {len(feature_cols)} feature columns.")
        print(f"Feature columns: {feature_cols}")
        out_path = args.output or "wide.csv"
        wide.to_csv(out_path, index=False)
        print(f"Saved to: {out_path}")


if __name__ == "__main__":
    main()
