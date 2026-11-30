"""
Self-test for subject.py (inter-subject PERMANOVA per activity, intra-subject discovery rate
per (activity, subject) cell, coverage table), synthetic data and hand-worked values only.
Protocol: see README.md, section "Methodology".

Run: python3 verify_subject.py   (prints ALL TESTS OK, exits non-zero on failure)
"""

import sys as _sys
from pathlib import Path as _Path

# The analysis modules live in ../analysis and import each other by flat name.
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "analysis"))


import sys

import numpy as np

import subject

RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(f"TEST {name} {'OK' if cond else 'FAILED'} {detail}".rstrip())


def test_inter_subject_hand_case():
    # 3 subjects x 3 runs on one feature: {1,2,3} {4,5,6} {7,8,9}
    # SST=60, SSW=3*2=6, R2=0.9; R2_exp=(3-1)/(9-1)=0.25; R2_adj=(0.9-0.25)/0.75=13/15
    X = np.arange(1.0, 10.0).reshape(-1, 1)
    subj = np.array(["s1"] * 3 + ["s2"] * 3 + ["s3"] * 3)
    r = subject.inter_subject_activity(X, subj, n_perm=999, seed=1)
    check("1a - hand case 3 subjects x 3 runs: R2=0.9, R2_adj=13/15, 3 subjects / 9 runs used",
          r["evaluable"] and abs(r["R2"] - 0.9) < 1e-12 and abs(r["R2_adj"] - 13 / 15) < 1e-12
          and (r["subjects_used"], r["runs_used"]) == (3, 9),
          f"R2={r['R2']:.4f} R2_adj={r['R2_adj']:.4f}")


def test_inter_subject_eligibility():
    X = np.concatenate([np.arange(1.0, 10.0), [20.0, 21.0]]).reshape(-1, 1)
    subj = np.array(["s1"] * 3 + ["s2"] * 3 + ["s3"] * 3 + ["s4"] * 2)  # s4 has only 2 runs
    r = subject.inter_subject_activity(X, subj, n_perm=99, seed=1)
    check("2a - a subject with 2 runs is excluded (min_runs=3): same result as the hand case, 3 subjects used",
          r["subjects_used"] == 3 and r["runs_used"] == 9 and abs(r["R2_adj"] - 13 / 15) < 1e-12)

    r2 = subject.inter_subject_activity(X, subj, min_runs=2, n_perm=99, seed=1)
    check("2b - min_runs=2 lets the 2-run subject in (4 subjects, 11 runs)",
          r2["subjects_used"] == 4 and r2["runs_used"] == 11, f"used={r2['subjects_used']}/{r2['runs_used']}")

    two = subject.inter_subject_activity(X[:6], subj[:6], n_perm=99, seed=1)
    check("2c - fewer than 3 valid subjects: not evaluable, with a reason and no values",
          two["evaluable"] is False and two["R2_adj"] is None and two["pval"] is None
          and "subjects" in two["reason"], f"reason={two.get('reason')}")
    ok2 = subject.inter_subject_activity(X[:6], subj[:6], min_subjects=2, n_perm=99, seed=1)
    check("2d - min_subjects=2 makes the 2-subject activity evaluable", ok2["evaluable"] and ok2["R2_adj"] is not None)


def _std(a):
    return (a - a.mean(axis=0)) / a.std(axis=0, ddof=1)


def test_intra_subject_discovery():
    cluster = lambda v, n: np.ones((n, 2)) * v  # n identical runs
    X = np.vstack([cluster(0.0, 12), cluster(5.0, 12), np.random.default_rng(1).normal(size=(10, 2))])
    acts = np.array(["A"] * 34)
    subs = np.array(["s1"] * 24 + ["s2"] * 10)
    t = subject.intra_subject_discovery(X, acts, subs, min_n=20, n_orders=30, seed=1)
    check("4a - only the cell with n>=20 (A/s1) gets a discovery rate; A/s2 (10 runs) has none",
          set(t["subject"]) == {"s1"} and len(t) == 3, f"subjects={sorted(set(t['subject']))} rows={len(t)}")
    r = t[t["percentile"] == 15].iloc[0]
    check("4b - two clusters of identical runs: rate 0, n=24, 5 runs in the last 20% (24 - int(19.2))",
          r["rate"] == 0.0 and r["n"] == 24 and r["n_tail"] == 5, f"rate={r['rate']} n={r['n']} n_tail={r['n_tail']}")
    t2 = subject.intra_subject_discovery(X, acts, subs, min_n=10, n_orders=30, seed=1)
    check("4c - min_n=10 lets A/s2 in (parameter)", set(t2["subject"]) == {"s1", "s2"})


def test_coverage_table():
    # walk: s1 5 runs, s2 3, s3 2, s4 1 ; sit: s1 20 runs, s2 5
    acts = np.array(["walk"] * 11 + ["sit"] * 25)
    subs = np.array(["s1"] * 5 + ["s2"] * 3 + ["s3"] * 2 + ["s4"] + ["s1"] * 20 + ["s2"] * 5)
    t = subject.coverage_table(acts, subs).set_index("activity")
    w, s_ = t.loc["walk"], t.loc["sit"]
    check("5a - walk: 11 runs, 4 subjects, 2 with >=3 runs, 0 with >=20",
          (w["n_runs"], w["n_subjects"], w["subjects_ge_inter"], w["subjects_ge_disc"]) == (11, 4, 2, 0),
          f"row={w.tolist()}")
    check("5b - sit: 25 runs, 2 subjects, 2 with >=3, 1 with >=20",
          (s_["n_runs"], s_["n_subjects"], s_["subjects_ge_inter"], s_["subjects_ge_disc"]) == (25, 2, 2, 1),
          f"row={s_.tolist()}")
    t2 = subject.coverage_table(acts, subs, min_runs=2, min_n_disc=5).set_index("activity")
    check("5c - thresholds are parameters (2/5): walk has 3 subjects with >=2, 1 with >=5",
          (t2.loc["walk", "subjects_ge_inter"], t2.loc["walk", "subjects_ge_disc"]) == (3, 1))


def test_run():
    import tempfile
    from pathlib import Path

    import pandas as pd

    rng = np.random.default_rng(9)
    rows = []
    for act in ("walk", "sit"):
        for u in range(4):
            for _ in range(5 if u < 3 else 2):
                rows.append({"activity": act, "user": f"u{u}",
                             **{f"f{i}": rng.normal(u * 2.0, 1.0) * 5 + 100 for i in range(3)}})
    df = pd.DataFrame(rows); feats = ["f0", "f1", "f2"]
    scaled = df.copy(); scaled[feats] = scaled[feats] * 7.0 + 1000.0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        df.to_csv(tmp / "a.csv", index=False); scaled.to_csv(tmp / "b.csv", index=False)
        ra = subject.run(str(tmp / "a.csv"), "activity", "user", feats, n_perm=99, n_orders=10, seed=1, output_dir=str(tmp / "out"))
        rb = subject.run(str(tmp / "b.csv"), "activity", "user", feats, n_perm=99, n_orders=10, seed=1)
        r2 = subject.run(str(tmp / "a.csv"), "activity", "user", feats, min_runs=2, n_perm=99, n_orders=10, seed=1)
        files = sorted(p.name for p in (tmp / "out").iterdir())
    ia = ra["inter"].set_index("activity")["R2_adj"]; ib = rb["inter"].set_index("activity")["R2_adj"]
    check("6a - results invariant to an affine rescaling of the features (global z-score)",
          np.allclose(ia.values, ib.values, atol=1e-9), f"{ia.round(6).tolist()} vs {ib.round(6).tolist()}")
    check("6b - writes the three CSVs (coverage, inter-subject, intra discovery)",
          files == ["coverage.csv", "inter_subject.csv", "intra_discovery.csv"], f"files={files}")
    n_used = lambda r: int(r["inter"].set_index("activity").loc["walk", "subjects_used"])
    check("6c - min_runs parameter changes who enters the inter-subject test (3 vs 4 subjects)",
          (n_used(ra), n_used(r2)) == (3, 4), f"{n_used(ra)} vs {n_used(r2)}")


def main():
    test_inter_subject_hand_case()
    test_inter_subject_eligibility()
    test_intra_subject_discovery()
    test_coverage_table()
    test_run()
    ok = all(RESULTS)
    print("ALL TESTS OK" if ok else "AT LEAST ONE TEST FAILED")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
