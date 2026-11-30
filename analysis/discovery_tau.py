"""
Tail discovery rate per activity at several tau percentiles, written to
<dataset>/reports/discovery_by_tau.csv (one row per activity and percentile, with coverage = 1 - rate).
Same data preparation as report.run_dataset (no duration filter); only the discovery step is rerun.
"""

import argparse
import tempfile
from pathlib import Path

import pandas as pd

import discovery


def run_dataset(dataset_dir: str, percentiles=(10, 15, 25), n_orders: int = 1000, seed: int = 42,
                min_n: int = 20, activity_col: str = "activity") -> pd.DataFrame:
    d = Path(dataset_dir)
    wide = pd.read_csv(d / "scalar_metrics_wide.csv")
    feats = [c for c in wide.columns if c not in ("user", "execution", "activity")]
    with tempfile.TemporaryDirectory() as tmp:
        csv = str(Path(tmp) / "wide.csv")
        wide.to_csv(csv, index=False)
        res = discovery.run(csv, activity_col, feats, percentiles=percentiles, n_orders=n_orders,
                            min_n=min_n, seed=seed)
    t = res["table"]
    t["coverage"] = 1 - t["rate"]
    t.to_csv(d / "reports" / "discovery_by_tau.csv", index=False)
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dataset_dirs", nargs="+")
    ap.add_argument("--percentiles", type=float, nargs="+", default=[10, 15, 25])
    ap.add_argument("--n-orders", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-n", type=int, default=20)
    a = ap.parse_args()
    pcts = tuple(int(p) if float(p).is_integer() else p for p in a.percentiles)
    for ds in a.dataset_dirs:
        run_dataset(ds, pcts, a.n_orders, a.seed, a.min_n)
        print(f"{ds}: written {ds}/reports/discovery_by_tau.csv")


if __name__ == "__main__":
    main()
