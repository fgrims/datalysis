"""
Omnibus PERMANOVA + PERMDISP per dataset, written to <dataset>/reports/omnibus.csv (one row)
and <dataset>/reports/omnibus_dispersion.csv (mean distance to centroid per activity).
Same data preparation and defaults as report.run_dataset (9999 permutations, seed 42, no duration
filter), so the PERMANOVA values must match reports/summary.csv; PERMDISP was missing from report.py.
"""

import argparse
from pathlib import Path

import pandas as pd

from pairwise import adjusted_r2
from permanova import permanova, permdisp, prepare_data


def run_dataset(dataset_dir: str, n_perm: int = 9999, seed: int = 42, activity_col: str = "activity") -> dict:
    d = Path(dataset_dir)
    wide = pd.read_csv(d / "scalar_metrics_wide.csv")
    feats = [c for c in wide.columns if c not in ("user", "execution", "activity")]
    df = prepare_data(wide, feats, activity_col)
    X, labels = df[feats].values, df[activity_col].values

    pa = permanova(X, labels, n_perm=n_perm, seed=seed)
    pd_ = permdisp(X, labels, n_perm=n_perm, seed=seed)
    row = {"dataset": d.name, "N": int(pa["N"]), "g": int(pa["k"]), "p_features": len(feats),
           "n_perm": n_perm, "seed": seed,
           "permanova_F": float(pa["F"]), "R2": float(pa["R2"]),
           "R2_adj": float(adjusted_r2(pa["R2"], n=pa["N"], g=pa["k"])), "permanova_p": float(pa["pval"]),
           "permdisp_F": float(pd_["F"]), "permdisp_p": float(pd_["pval"])}
    out = d / "reports"
    out.mkdir(exist_ok=True)
    pd.DataFrame([row]).to_csv(out / "omnibus.csv", index=False)
    pd.DataFrame({"group": list(pd_["z_mean_by_group"]),
                  "mean_dist_to_centroid": list(pd_["z_mean_by_group"].values()),
                  "trace_S": [pd_["trace_by_group"][g] for g in pd_["z_mean_by_group"]]}
                 ).to_csv(out / "omnibus_dispersion.csv", index=False)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dataset_dirs", nargs="+")
    ap.add_argument("--n-perm", type=int, default=9999)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    for ds in a.dataset_dirs:
        r = run_dataset(ds, a.n_perm, a.seed)
        print(f"{ds}: PERMANOVA F={r['permanova_F']:.2f} R2={r['R2']:.4f} R2_adj={r['R2_adj']:.4f} "
              f"p={r['permanova_p']:.4g} | PERMDISP F={r['permdisp_F']:.2f} p={r['permdisp_p']:.4g}")


if __name__ == "__main__":
    main()
