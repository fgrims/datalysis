"""
Subject level, per activity:
  - PERMANOVA + PERMDISP with the subjects as groups -> <dataset>/reports/inter_subject_full.csv
    Same inclusion rule as subject.inter_subject_activity (subjects with >= min_runs runs,
    activity evaluable with >= min_subjects of them), same global z-score, 9999 permutations,
    seed 42: the PERMANOVA values must match reports/inter_subject.csv.
  - intra-subject coverage (1 - tail discovery rate) summarised per activity and tau percentile
    from reports/intra_discovery.csv (cells with >= 20 runs) -> <dataset>/reports/intra_coverage.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from pairwise import adjusted_r2
from permanova import permanova, permdisp, prepare_data


def inter_subject_full(X, subjects, min_runs=3, min_subjects=3, n_perm=9999, seed=42) -> dict:
    subjects = np.asarray(subjects)
    ids, counts = np.unique(subjects, return_counts=True)
    keep = ids[counts >= min_runs]
    mask = np.isin(subjects, keep)
    res = {"evaluable": len(keep) >= min_subjects, "subjects_used": int(len(keep)), "runs_used": int(mask.sum())}
    if not res["evaluable"]:
        res["reason"] = f"fewer than {min_subjects} subjects with at least {min_runs} runs ({len(keep)} found)"
        return res
    pa = permanova(X[mask], subjects[mask], n_perm=n_perm, seed=seed)
    pdp = permdisp(X[mask], subjects[mask], n_perm=n_perm, seed=seed)
    res.update(permanova_F=float(pa["F"]), R2=float(pa["R2"]),
               R2_adj=float(adjusted_r2(pa["R2"], n=int(mask.sum()), g=len(keep))), permanova_p=float(pa["pval"]),
               permdisp_F=float(pdp["F"]), permdisp_p=float(pdp["pval"]))
    return res


def intra_coverage(intra_discovery: pd.DataFrame, activities) -> pd.DataFrame:
    rows = []
    for act in activities:
        sub = intra_discovery[intra_discovery["activity"] == act]
        if sub.empty:
            rows.append({"activity": act, "percentile": None, "subjects_used": 0})
            continue
        for pct, g in sub.groupby("percentile"):
            cov = 1 - g["rate"]
            rows.append({"activity": act, "percentile": pct, "subjects_used": int(len(g)),
                         "coverage_median": float(cov.median()), "coverage_min": float(cov.min()),
                         "coverage_max": float(cov.max())})
    return pd.DataFrame(rows)


def run_dataset(dataset_dir, n_perm=9999, seed=42, min_runs=3, min_subjects=3,
                activity_col="activity", subject_col="user"):
    d = Path(dataset_dir)
    wide = pd.read_csv(d / "scalar_metrics_wide.csv")
    feats = [c for c in wide.columns if c not in ("user", "execution", "activity")]
    df = prepare_data(wide, feats, activity_col)
    X = df[feats].values
    acts, subs = df[activity_col].values, df[subject_col].values
    rows = []
    for act in sorted(np.unique(acts)):
        m = acts == act
        rows.append({"activity": act, "n_runs": int(m.sum()), "n_subjects": int(len(np.unique(subs[m]))),
                     **inter_subject_full(X[m], subs[m], min_runs, min_subjects, n_perm, seed)})
    inter = pd.DataFrame(rows)
    inter.to_csv(d / "reports" / "inter_subject_full.csv", index=False)
    disc = pd.read_csv(d / "reports" / "intra_discovery.csv")
    intra_coverage(disc, sorted(np.unique(acts))).to_csv(d / "reports" / "intra_coverage.csv", index=False)
    return inter


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dataset_dirs", nargs="+")
    ap.add_argument("--n-perm", type=int, default=9999)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-runs", type=int, default=3)
    ap.add_argument("--min-subjects", type=int, default=3)
    a = ap.parse_args()
    for ds in a.dataset_dirs:
        t = run_dataset(ds, a.n_perm, a.seed, a.min_runs, a.min_subjects)
        print(f"== {ds}\n{t.to_string(index=False)}")


if __name__ == "__main__":
    main()
