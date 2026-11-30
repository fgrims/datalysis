"""
Inter-subject PERMANOVA per activity, intra-subject discovery rate per
(activity, subject) cell, and the coverage table.
Protocol: see README.md, section "Methodology".
"""

import numpy as np

from pairwise import adjusted_r2
from permanova import permanova


def inter_subject_activity(X: np.ndarray, subjects: np.ndarray, min_runs: int = 3, min_subjects: int = 3,
                           n_perm: int = 9999, seed: int = 42) -> dict:
    """PERMANOVA inside one activity with the subjects as groups. Only subjects with at
    least min_runs runs enter; the activity is evaluable with at least min_subjects of them."""
    subjects = np.asarray(subjects)
    ids, counts = np.unique(subjects, return_counts=True)
    keep = ids[counts >= min_runs]
    mask = np.isin(subjects, keep)
    res = {"evaluable": len(keep) >= min_subjects, "subjects_used": int(len(keep)),
           "runs_used": int(mask.sum()), "R2": None, "R2_adj": None, "pval": None, "reason": None}
    if not res["evaluable"]:
        res["reason"] = (f"fewer than {min_subjects} subjects with at least {min_runs} runs "
                         f"({len(keep)} found)")
        return res
    pa = permanova(X[mask], subjects[mask], n_perm=n_perm, seed=seed)
    res.update(R2=pa["R2"], R2_adj=adjusted_r2(pa["R2"], n=int(mask.sum()), g=len(keep)), pval=pa["pval"])
    return res


def intra_subject_discovery(X_all: np.ndarray, activities: np.ndarray, subjects: np.ndarray,
                            min_n: int = 20, percentiles=(10, 15, 25), n_orders: int = 1000,
                            seed: int = 42):
    """Tail discovery rate of each (activity, subject) cell with at least min_n runs
    (reuses discovery.class_discovery). Cells below min_n get no row."""
    import pandas as pd

    from discovery import class_discovery

    activities, subjects = np.asarray(activities), np.asarray(subjects)
    rows = []
    for act in sorted(np.unique(activities)):
        for sub in sorted(np.unique(subjects[activities == act])):
            Xc = X_all[(activities == act) & (subjects == sub)]
            if len(Xc) < min_n:
                continue
            res = class_discovery(Xc, percentiles=percentiles, n_orders=n_orders, seed=seed)
            for pct, v in res["by_percentile"].items():
                rows.append({"activity": act, "subject": sub, "percentile": pct, "tau": v["tau"],
                             "n": res["n"], "n_tail": res["n_tail"], "rate": v["rate"],
                             "rate_p10": v["rate_p10"], "rate_p90": v["rate_p90"]})
    return pd.DataFrame(rows, columns=["activity", "subject", "percentile", "tau", "n", "n_tail",
                                       "rate", "rate_p10", "rate_p90"])


def coverage_table(activities: np.ndarray, subjects: np.ndarray, min_runs: int = 3, min_n_disc: int = 20):
    """One row per activity: runs, subjects, and how many subjects reach the run thresholds of
    the inter-subject test (min_runs) and the intra-subject discovery rate (min_n_disc)."""
    import pandas as pd

    activities, subjects = np.asarray(activities), np.asarray(subjects)
    rows = []
    for act in sorted(np.unique(activities)):
        _, counts = np.unique(subjects[activities == act], return_counts=True)
        rows.append({"activity": act, "n_runs": int(counts.sum()), "n_subjects": int(len(counts)),
                     "subjects_ge_inter": int((counts >= min_runs).sum()),
                     "subjects_ge_disc": int((counts >= min_n_disc).sum())})
    return pd.DataFrame(rows)


def run(csv_path: str, activity_col: str, subject_col: str, feature_cols: list, min_runs: int = 3,
        min_subjects: int = 3, min_n_disc: int = 20, n_perm: int = 9999,
        n_orders: int = 1000, seed: int = 42, output_dir: str = None) -> dict:
    """All subject-level analyses on a wide CSV. The global z-score (dropna + standardize) is
    computed once on the whole dataset; every analysis then works on its row subselection."""
    import pandas as pd
    from pathlib import Path

    from permanova import prepare_data

    df = prepare_data(pd.read_csv(csv_path), feature_cols, activity_col)
    X = df[feature_cols].values
    acts, subs = df[activity_col].values, df[subject_col].values

    inter_rows = []
    for act in sorted(np.unique(acts)):
        m = acts == act
        r = inter_subject_activity(X[m], subs[m], min_runs=min_runs, min_subjects=min_subjects,
                                   n_perm=n_perm, seed=seed)
        inter_rows.append({"activity": act, **r})
    out = {"coverage": coverage_table(acts, subs, min_runs, min_n_disc),
           "inter": pd.DataFrame(inter_rows)}
    out["intra_discovery"] = intra_subject_discovery(X, acts, subs, min_n=min_n_disc, n_orders=n_orders, seed=seed)
    if output_dir:
        d = Path(output_dir)
        d.mkdir(parents=True, exist_ok=True)
        out["coverage"].to_csv(d / "coverage.csv", index=False)
        out["inter"].to_csv(d / "inter_subject.csv", index=False)
        out["intra_discovery"].to_csv(d / "intra_discovery.csv", index=False)
    return out


def main():
    import argparse

    ap = argparse.ArgumentParser(description="Subject-level analyses: inter-subject PERMANOVA, "
                                             "intra-subject discovery rate, coverage table.")
    ap.add_argument("csv_path")
    ap.add_argument("--activity-col", default="activity")
    ap.add_argument("--subject-col", default="user")
    ap.add_argument("--feature-cols", nargs="+", required=True)
    ap.add_argument("--min-runs", type=int, default=3, help="inter-subject: minimum runs per subject")
    ap.add_argument("--min-subjects", type=int, default=3, help="minimum subjects to evaluate an activity")
    ap.add_argument("--min-n-disc", type=int, default=20, help="intra-subject discovery: minimum runs per cell")
    ap.add_argument("--n-perm", type=int, default=9999)
    ap.add_argument("--n-orders", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output-dir", default="subject_level")
    a = ap.parse_args()
    res = run(a.csv_path, a.activity_col, a.subject_col, a.feature_cols, a.min_runs, a.min_subjects,
              a.min_n_disc, a.n_perm, a.n_orders, a.seed, a.output_dir)
    print(res["inter"][["activity", "evaluable", "subjects_used", "runs_used", "R2_adj", "pval"]].to_string(index=False))
    print(f"CSVs written to {a.output_dir}/")


if __name__ == "__main__":
    main()
