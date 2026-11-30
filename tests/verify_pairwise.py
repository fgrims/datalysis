"""
Self-test for pairwise.py (pairwise PERMANOVA/PERMDISP, Holm, adjusted R2), using
synthetic data and hand-worked values only — no dependency on any real dataset.
Expected values come from independent sources (hand computation, literal tables
from the reference implementations listed in README.md), never from
re-running the code's own formula.

Run: python3 verify_pairwise.py   (prints ALL TESTS OK, exits non-zero on failure)
"""

import sys as _sys
from pathlib import Path as _Path

# The analysis modules live in ../analysis and import each other by flat name.
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "analysis"))


import sys

import numpy as np

import pairwise

RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(f"TEST {name} {'OK' if cond else 'FAILED'} {detail}".rstrip())


def test_adjusted_r2():
    # hand case: n=6, x=1..6, groups {1,2,3} vs {4,5,6}: R2 = 27/35, R2_adj = 5/7
    got = pairwise.adjusted_r2(27 / 35, n=6, g=2)
    check("1a - adjusted R2, hand case 3+3 -> 5/7", abs(got - 5 / 7) < 1e-12, f"got={got:.6f}")

    # can be negative: R2=0.01, n=10, g=2 -> (0.01 - 1/9)/(1 - 1/9) = -0.11375
    got = pairwise.adjusted_r2(0.01, n=10, g=2)
    check("1b - adjusted R2 can be negative (not clipped)", abs(got - (-0.11375)) < 1e-9, f"got={got:.6f}")

    # Ezekiel form 1-(1-R2)(n-1)/(n-g), written independently, with g=3
    r2, n, g = 0.4, 30, 3
    ezekiel = 1 - (1 - r2) * (n - 1) / (n - g)
    got = pairwise.adjusted_r2(r2, n=n, g=g)
    check("1c - adjusted R2 equals Ezekiel form (g=3)", abs(got - ezekiel) < 1e-12, f"got={got:.6f}")


def test_holm():
    # hand case (reference worked example): sorted 0.005*4, 0.01*3, 0.03*2, 0.04*1 -> 0.02, 0.03, 0.06, 0.04->0.06
    p = [0.01, 0.04, 0.03, 0.005]
    got = pairwise.holm(p)
    check("2a - Holm, hand case -> [0.03, 0.06, 0.06, 0.02]",
          np.allclose(got, [0.03, 0.06, 0.06, 0.02], atol=1e-12), f"got={np.round(got, 4).tolist()}")

    check("2b - Holm with m=1 is the identity", np.allclose(pairwise.holm([0.037]), [0.037]))

    # adjusted p are capped at 1 and never exceed Bonferroni min(1, m*p)
    p = [0.9, 0.5, 0.2, 0.0001]
    got = pairwise.holm(p)
    bonf = np.minimum(1.0, len(p) * np.asarray(p))
    check("2c - Holm capped at 1 and <= Bonferroni", got.max() <= 1.0 and np.all(got <= bonf + 1e-12),
          f"got={np.round(got, 4).tolist()}")


def test_min_exact_p():
    # literal values from the reference table (C(n, n_A) distinct assignments; equal sizes -> 2/C)
    cases = [((3, 3), 0.1), ((3, 4), 1 / 35), ((5, 5), 2 / 252), ((8, 8), 1.554e-4)]
    bad = [(ab, pairwise.min_exact_p(*ab), exp) for ab, exp in cases
           if abs(pairwise.min_exact_p(*ab) - exp) > 1e-3 * exp + 1e-12]
    check("3a - minimum exact permutation p matches the reference table", not bad, f"mismatches={bad}")

    # with m=153 comparisons (PAMAP2, WISDM): 7+7 cannot reach 0.05/153, 8+8 can
    check("3b - 7+7 is not reachable with m=153", pairwise.p_reachable(7, 7, m=153) is False)
    check("3c - 8+8 is reachable with m=153", pairwise.p_reachable(8, 8, m=153) is True)
    check("3d - 3+3 is not reachable even with m=1", pairwise.p_reachable(3, 3, m=1) is False)


def test_permanova_hand_case():
    from permanova import permanova

    labels = np.array(["A", "A", "A", "B", "B", "B"])
    x = np.arange(1.0, 7.0).reshape(-1, 1)
    res = permanova(x, labels, n_perm=9999, seed=1)
    check("4a - hand case 3+3: R2=27/35 and F=13.5",
          abs(res["R2"] - 27 / 35) < 1e-12 and abs(res["F"] - 13.5) < 1e-9,
          f"R2={res['R2']:.6f} F={res['F']:.4f}")

    # exact p = 2/20 = 0.1 (observed labelling and its complement have the same F);
    # MC with 9999 perms has sd ~0.003, so 4 sd = 0.012. Rescaling must not change it:
    # irrational scales make the observed and the complement F differ in the last
    # float digits, which a strict '>=' would turn into a lost tie (p ~ 0.05).
    bad = []
    for scale in (1.0, np.pi / 7, np.sqrt(2) * 1e3, 1e-3 / 3):
        p = permanova(x * scale + 5.0, labels, n_perm=9999, seed=1)["pval"]
        if abs(p - 0.1) > 0.012:
            bad.append((round(float(scale), 6), round(p, 4)))
    check("4b - exact p=0.1 preserved under rescaling (ties not lost)", not bad, f"bad={bad}")


def _pseudo_f_from_distances(D2, idx_a, n):
    """Pseudo-F for two groups, from the squared-distance matrix (independent of permanova.py)."""
    mask = np.zeros(n, dtype=bool)
    mask[list(idx_a)] = True
    sst = np.sum(np.triu(D2, k=1)) / n
    ssw = 0.0
    for idx in (np.where(mask)[0], np.where(~mask)[0]):
        ssw += np.sum(np.triu(D2[np.ix_(idx, idx)], k=1)) / len(idx)
    return ((sst - ssw) / 1) / (ssw / (n - 2))


def test_permanova_vs_exact_enumeration():
    from itertools import combinations
    from permanova import permanova
    from scipy.spatial.distance import pdist, squareform

    rng = np.random.default_rng(7)
    X = rng.normal(size=(8, 5))
    X[:4] += 0.9  # a modest shift, so the exact p is not extreme
    labels = np.array(["A"] * 4 + ["B"] * 4)
    D2 = squareform(pdist(X)) ** 2
    f_obs = _pseudo_f_from_distances(D2, range(4), 8)
    f_all = np.array([_pseudo_f_from_distances(D2, c, 8) for c in combinations(range(8), 4)])
    p_exact = np.sum(f_all >= f_obs - 1e-9) / len(f_all)  # 70 assignments, ties counted
    p_mc = permanova(X, labels, n_perm=9999, seed=3)["pval"]
    tol = 4 * np.sqrt(p_exact * (1 - p_exact) / 9999) + 1e-4
    check("4c - Monte Carlo p matches exact enumeration (4+4, 5 features)", abs(p_mc - p_exact) <= tol,
          f"exact={p_exact:.4f} MC={p_mc:.4f} tol={tol:.4f}")


def _pair(res, a, b):
    return next(r for r in res["pairs"] if (r["a"], r["b"]) in ((a, b), (b, a)))


def test_pairwise_subselection():
    # groups A={1,2,3}, B={4,5,6}, C={100,101,102} on one (already standardized) feature.
    # Pair (A,B) is exactly the 3+3 hand case: R2=27/35, R2_adj=5/7.
    x = np.array([1, 2, 3, 4, 5, 6, 100, 101, 102], dtype=float).reshape(-1, 1)
    labels = np.array(["A"] * 3 + ["B"] * 3 + ["C"] * 3)
    res = pairwise.pairwise_permanova(x, labels, n_perm=499, seed=1)
    ab = _pair(res, "A", "B")
    check("5a - pair (A,B) is the row subselection: R2=27/35, R2_adj=5/7, n=3+3",
          abs(ab["R2"] - 27 / 35) < 1e-12 and abs(ab["R2_adj"] - 5 / 7) < 1e-12 and (ab["n_a"], ab["n_b"]) == (3, 3),
          f"R2={ab['R2']:.6f} R2_adj={ab['R2_adj']:.6f}")
    check("5b - all 3 pairs of 3 groups are listed", len(res["pairs"]) == 3, f"n_pairs={len(res['pairs'])}")


def test_pairwise_testability():
    # group D has only 2 runs: below the default min_n=3 every pair with D is untestable
    x = np.array([1, 2, 3, 4, 5, 6, 50, 51], dtype=float).reshape(-1, 1)
    labels = np.array(["A"] * 3 + ["B"] * 3 + ["D"] * 2)
    res = pairwise.pairwise_permanova(x, labels, n_perm=99, seed=1)
    untestable = sorted((r["a"], r["b"]) for r in res["pairs"] if not r["testable"])
    check("5c - pairs with a group of 2 runs are listed as untestable at default min_n=3",
          untestable == [("A", "D"), ("B", "D")] and _pair(res, "A", "B")["testable"], f"untestable={untestable}")
    check("5d - untestable pairs carry no R2_adj", all(r["R2_adj"] is None for r in res["pairs"] if not r["testable"]))
    res2 = pairwise.pairwise_permanova(x, labels, n_perm=99, seed=1, min_n=2)
    check("5e - min_n=2 makes the pairs with D testable", all(r["testable"] for r in res2["pairs"]),
          f"testable={[r['testable'] for r in res2['pairs']]}")


def test_pairwise_holm_family():
    # A, B, C have 3 runs each (3 testable pairs); D has 2 runs (untestable, must not count in m)
    x = np.array([1, 2, 3, 4, 5, 6, 10, 11, 12, 50, 51], dtype=float).reshape(-1, 1)
    labels = np.array(["A"] * 3 + ["B"] * 3 + ["C"] * 3 + ["D"] * 2)
    res = pairwise.pairwise_permanova(x, labels, n_perm=999, seed=1)
    tested = [r for r in res["pairs"] if r["testable"]]
    p_min = min(r["pval"] for r in tested)
    p_holm_min = min(r["p_holm"] for r in tested)
    check("5f - Holm family = testable pairs only: smallest adjusted p = 3 * smallest raw p (m=3, not 6)",
          len(tested) == 3 and abs(p_holm_min - min(1.0, 3 * p_min)) < 1e-12, f"m={len(tested)} p_min={p_min:.4f} p_holm_min={p_holm_min:.4f}")
    check("5g - adjusted p >= raw p for every testable pair", all(r["p_holm"] >= r["pval"] - 1e-12 for r in tested))
    check("5h - 3+3 pairs are flagged 'p not reachable' (min exact p 0.1 > 0.05/3)",
          all(r["p_reachable"] is False for r in tested))
    check("5i - untestable pairs carry no p-values", all(r["pval"] is None and r["p_holm"] is None
                                                        for r in res["pairs"] if not r["testable"]))


def test_pairwise_summary():
    # A and B drawn from the same distribution, C far away: worst pair must be (A,B)
    rng = np.random.default_rng(11)
    X = np.vstack([rng.normal(0, 1, (12, 3)), rng.normal(0, 1, (12, 3)), rng.normal(6, 1, (12, 3))])
    labels = np.array(["A"] * 12 + ["B"] * 12 + ["C"] * 12)
    res = pairwise.pairwise_permanova(X, labels, n_perm=999, seed=1)
    s = res["summary"]
    check("5j - worst pair is the two identical groups, with R2_adj near 0",
          set(s["worst_pair"]) == {"A", "B"} and abs(s["min_R2_adj"]) < 0.1,
          f"worst={s['worst_pair']} min={s['min_R2_adj']:.4f}")
    r2s = sorted(r["R2_adj"] for r in res["pairs"])
    check("5k - median is the middle of the 3 pair R2_adj; min <= median",
          abs(s["median_R2_adj"] - r2s[1]) < 1e-12 and s["min_R2_adj"] <= s["median_R2_adj"])
    check("5l - counts: 3 testable, 1 not separable after Holm (A,B), 0 untestable",
          (s["n_testable"], s["n_not_separable"], s["n_untestable"]) == (3, 1, 0),
          f"counts={(s['n_testable'], s['n_not_separable'], s['n_untestable'])}")


def test_pairwise_permdisp():
    from scipy.stats import ttest_ind

    # P and Q: same centre, Q 6x wider; R: same width as P but shifted away
    rng = np.random.default_rng(5)
    X = np.vstack([rng.normal(0, 1, (20, 3)), rng.normal(0, 6, (20, 3)), rng.normal(8, 1, (20, 3))])
    labels = np.array(["P"] * 20 + ["Q"] * 20 + ["R"] * 20)
    res = pairwise.pairwise_permanova(X, labels, n_perm=999, seed=1)
    pq, pr, qr = _pair(res, "P", "Q"), _pair(res, "P", "R"), _pair(res, "Q", "R")

    # independent two-group identity: PERMDISP F = t^2 on the distances to each group's centroid
    def z(g):
        Xg = X[labels == g]
        return np.linalg.norm(Xg - Xg.mean(axis=0), axis=1)
    t = ttest_ind(z("P"), z("Q"), equal_var=True).statistic
    check("6a - pair PERMDISP F equals t^2 of the distances to centroid (P,Q)",
          abs(pq["F_disp"] - t ** 2) < 1e-8, f"F={pq['F_disp']:.4f} t^2={t ** 2:.4f}")
    check("6b - ambiguous = dispersions differ: (P,Q) and (Q,R) yes, (P,R) no",
          pq["ambiguous"] is True and qr["ambiguous"] is True and pr["ambiguous"] is False,
          f"flags P,Q={pq['ambiguous']} P,R={pr['ambiguous']} Q,R={qr['ambiguous']}")
    check("6c - summary counts the ambiguous pairs", res["summary"]["n_ambiguous"] == 2,
          f"n_ambiguous={res['summary']['n_ambiguous']}")


def test_cli_run():
    import tempfile
    from pathlib import Path

    import pandas as pd

    rng = np.random.default_rng(3)
    rows = []
    for g, n, shift in (("A", 10, 0.0), ("B", 10, 4.0), ("D", 2, 9.0)):
        for _ in range(n):
            rows.append({"activity": g, **{f"f{i}": rng.normal(shift, 1) * 5 + 100 for i in range(3)}})
    df = pd.DataFrame(rows)
    feats = ["f0", "f1", "f2"]
    with tempfile.TemporaryDirectory() as tmp:
        csv = Path(tmp) / "wide.csv"
        df.to_csv(csv, index=False)
        out3 = Path(tmp) / "pairs3.csv"
        r3 = pairwise.run(str(csv), "activity", feats, n_perm=99, seed=1, min_n=3, output_csv=str(out3))
        r2 = pairwise.run(str(csv), "activity", feats, n_perm=99, seed=1, min_n=2, output_csv=str(Path(tmp) / "p2.csv"))
        table = pd.read_csv(out3)
    check("7a - CSV has one row per pair (3 groups -> 3 rows) with the agreed columns",
          len(table) == 3 and {"a", "b", "n_a", "n_b", "testable", "R2_adj", "pval", "p_holm",
                               "p_reachable", "ambiguous"} <= set(table.columns), f"cols={list(table.columns)}")
    check("7b - min_n parameter changes the outcome (untestable 2 at min_n=3, 0 at min_n=2)",
          (r3["summary"]["n_untestable"], r2["summary"]["n_untestable"]) == (2, 0),
          f"{r3['summary']['n_untestable']} vs {r2['summary']['n_untestable']}")
    # global z-score done once on the whole dataset, then subselection: unaffected by an offset/scale of the features
    shifted = df.copy(); shifted[feats] = shifted[feats] * 7.0 + 1000.0
    with tempfile.TemporaryDirectory() as tmp:
        csv2 = Path(tmp) / "w2.csv"; shifted.to_csv(csv2, index=False)
        rs = pairwise.run(str(csv2), "activity", feats, n_perm=99, seed=1, min_n=3, output_csv=str(Path(tmp) / "o.csv"))
    ab, ab_s = _pair(r3, "A", "B"), _pair(rs, "A", "B")
    check("7c - result invariant to affine rescaling of the features (global z-score)",
          abs(ab["R2_adj"] - ab_s["R2_adj"]) < 1e-9, f"{ab['R2_adj']:.6f} vs {ab_s['R2_adj']:.6f}")


def main():
    test_adjusted_r2()
    test_holm()
    test_min_exact_p()
    test_permanova_hand_case()
    test_permanova_vs_exact_enumeration()
    test_pairwise_subselection()
    test_pairwise_testability()
    test_pairwise_holm_family()
    test_pairwise_summary()
    test_pairwise_permdisp()
    test_cli_run()
    ok = all(RESULTS)
    print("ALL TESTS OK" if ok else "AT LEAST ONE TEST FAILED")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
