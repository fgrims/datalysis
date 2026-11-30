"""
Pairwise PERMANOVA / PERMDISP with Holm correction and adjusted R2, built on
permanova.py. Protocol: see README.md, section "Methodology".
"""


from math import comb

import numpy as np


def min_exact_p(n_a: int, n_b: int) -> float:
    """Smallest exact permutation p-value for two groups: 1/C(n, n_a); with equal
    sizes the swapped labelling has the same F, so 2/C(n, n_a)."""
    return (2 if n_a == n_b else 1) / comb(n_a + n_b, n_a)


def p_reachable(n_a: int, n_b: int, m: int, alpha: float = 0.05) -> bool:
    """Whether the pair can reach significance after Holm with m tests:
    min exact p <= alpha/m (Holm's first step is the strictest)."""
    return min_exact_p(n_a, n_b) <= alpha / m


def holm(pvals) -> np.ndarray:
    """Holm step-down adjusted p-values, returned in the input order."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.minimum(np.maximum.accumulate(p[order] * np.arange(m, 0, -1)), 1.0)
    out = np.empty(m)
    out[order] = adj
    return out


def adjusted_r2(r2: float, n: int, g: int) -> float:
    """R2_adj = (R2 - R2_exp) / (1 - R2_exp), with R2_exp = (g-1)/(n-1).
    Can be negative; not clipped."""
    r2_exp = (g - 1) / (n - 1)
    return (r2 - r2_exp) / (1 - r2_exp)


def pairwise_permanova(X: np.ndarray, labels: np.ndarray, n_perm: int = 9999, seed: int = 42,
                       min_n: int = 3, alpha: float = 0.05) -> dict:
    """One PERMANOVA per pair of groups on the row subselection of X (already
    globally standardized by the caller: no per-pair re-standardization).
    Pairs where a group has fewer than min_n runs are listed as untestable."""
    from itertools import combinations

    from permanova import permanova, permdisp

    labels = np.asarray(labels)
    pairs = []
    for a, b in combinations(sorted(np.unique(labels)), 2):
        mask = (labels == a) | (labels == b)
        n_a, n_b = int(np.sum(labels == a)), int(np.sum(labels == b))
        row = {"a": a, "b": b, "n_a": n_a, "n_b": n_b, "testable": min(n_a, n_b) >= min_n,
               "R2": None, "R2_adj": None, "pval": None, "p_holm": None, "p_reachable": None,
               "F_disp": None, "pdisp": None, "pdisp_holm": None, "ambiguous": None}
        if row["testable"]:
            res = permanova(X[mask], labels[mask], n_perm=n_perm, seed=seed)
            row["R2"] = res["R2"]
            row["R2_adj"] = adjusted_r2(res["R2"], n=n_a + n_b, g=2)
            row["pval"] = res["pval"]
            dres = permdisp(X[mask], labels[mask], n_perm=n_perm, seed=seed)
            row["F_disp"], row["pdisp"] = dres["F"], dres["pval"]
        pairs.append(row)

    tested = [r for r in pairs if r["testable"]]
    if tested:
        for r, adj in zip(tested, holm([r["pval"] for r in tested])):
            r["p_holm"] = float(adj)
            r["p_reachable"] = p_reachable(r["n_a"], r["n_b"], m=len(tested))
        # PERMDISP: separate Holm family, same alpha; only marks the pair, never excludes it
        for r, adj in zip(tested, holm([r["pdisp"] for r in tested])):
            r["pdisp_holm"] = float(adj)
            r["ambiguous"] = bool(adj < alpha)

    summary = {"n_testable": len(tested), "n_untestable": len(pairs) - len(tested),
               "n_not_separable": sum(1 for r in tested if r["p_holm"] >= alpha),
               "n_ambiguous": sum(1 for r in tested if r["ambiguous"]),
               "worst_pair": None, "min_R2_adj": None, "median_R2_adj": None}
    if tested:
        worst = min(tested, key=lambda r: r["R2_adj"])
        summary.update(worst_pair=(worst["a"], worst["b"]), min_R2_adj=worst["R2_adj"],
                       median_R2_adj=float(np.median([r["R2_adj"] for r in tested])))
    return {"pairs": pairs, "summary": summary}


def run(csv_path: str, group_col: str, feature_cols: list, n_perm: int = 9999, seed: int = 42,
        min_n: int = 3, alpha: float = 0.05, output_csv: str = None) -> dict:
    """Load a wide CSV, standardize the features once over the whole dataset
    (dropna + global z-score, as permanova.prepare_data), run the pairwise
    analysis and optionally write one row per pair to output_csv."""
    import pandas as pd

    from permanova import prepare_data

    df = prepare_data(pd.read_csv(csv_path), feature_cols, group_col)
    res = pairwise_permanova(df[feature_cols].values, df[group_col].values, n_perm=n_perm,
                             seed=seed, min_n=min_n, alpha=alpha)
    if output_csv:
        pd.DataFrame(res["pairs"]).to_csv(output_csv, index=False)
    return res


def main():
    import argparse

    ap = argparse.ArgumentParser(description="Pairwise PERMANOVA/PERMDISP with Holm and adjusted R2.")
    ap.add_argument("csv_path")
    ap.add_argument("--group-col", required=True)
    ap.add_argument("--feature-cols", nargs="+", required=True)
    ap.add_argument("--n-perm", type=int, default=9999)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-n", type=int, default=3, help="minimum runs per group for a pair to be testable")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--output-csv", default="pairwise_pairs.csv")
    a = ap.parse_args()
    res = run(a.csv_path, a.group_col, a.feature_cols, a.n_perm, a.seed, a.min_n, a.alpha, a.output_csv)
    s = res["summary"]
    print(f"Pairs: testable={s['n_testable']} untestable={s['n_untestable']} "
          f"not separable after Holm={s['n_not_separable']} ambiguous (PERMDISP)={s['n_ambiguous']}")
    print(f"Worst pair: {s['worst_pair']} R2_adj min={s['min_R2_adj']} median={s['median_R2_adj']}")
    print(f"Pairs written to {a.output_csv}")


if __name__ == "__main__":
    main()
