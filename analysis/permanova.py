"""
PERMANOVA + PERMDISP: non-parametric alternative to MANOVA. Does not
assume multivariate normality or equal covariances across groups, and gets
its p-value by permutation instead of a theoretical distribution — so it is
always computable, even when n_g <= p for some group.

PERMANOVA tests whether group centroids (multivariate means) differ.
PERMDISP tests whether group dispersions (internal variability) differ — it
is the diagnostic companion to PERMANOVA: with unbalanced group sizes, a
significant PERMANOVA result could partly reflect dispersion differences
rather than true centroid separation, so always run both and read them
together (see docs/interpretation-guide.md).

With Euclidean distance, the PERMANOVA statistic computed from an N x N
distance matrix is mathematically identical to the classic multivariate
sum-of-squares decomposition (SST = SSA + SSW) computed directly from the
standardized coordinates in O(N*p) (McArdle & Anderson, 2001) — this
implementation uses the fast coordinate form and never builds the full
distance matrix, so it stays fast even for thousands of rows.

trace(S_g): mean squared distance from each group's own centroid, computed
SEPARATELY per group (no pooling). This is the correct way to quantify
intra-class variability when covariances are NOT homogeneous across groups
(so a single pooled MSE would be misleading). It is in the same units as
MSA (the PERMANOVA inter-group mean square), so the two are directly
comparable. Note that values change if you rerun on a different subset of
groups, because the global standardization step (mean/std over "the whole
dataset used") is recomputed each time; keep runs on the same group subset to
compare trace(S_g) values against each other.

CLI usage:
    python3 permanova.py data.csv --group-col activity --feature-cols mean std peak rms energy
    python3 permanova.py data.csv --group-col activity --feature-cols mean std peak rms energy --groups sphereActivity ladderActivity --n-perm 999
"""

import argparse
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


def prepare_data(df: pd.DataFrame, features: list, group_col: str) -> pd.DataFrame:
    """dropna + global z-score standardization (same transform for every group)."""
    sub = df.dropna(subset=features).copy()
    sub[features] = (sub[features] - sub[features].mean()) / sub[features].std()
    return sub


def _sum_sq_decomposition(X: np.ndarray, label_codes: np.ndarray, k: int, ns: np.ndarray):
    N, p = X.shape
    C = np.sum(X**2)
    xbar_overall = X.mean(axis=0)
    N_xbar2 = N * np.sum(xbar_overall**2)
    SST = C - N_xbar2

    S = np.zeros((k, p))
    np.add.at(S, label_codes, X)
    sum_term = np.sum(np.sum(S**2, axis=1) / ns)
    SSA = sum_term - N_xbar2
    SSW = SST - SSA
    return SST, SSA, SSW


def permanova(X: np.ndarray, labels: np.ndarray, n_perm: int = 999, seed: int = 42) -> dict:
    groups = sorted(pd.unique(labels))
    k = len(groups)
    code_of = {g: i for i, g in enumerate(groups)}
    label_codes = np.array([code_of[l] for l in labels])
    ns = np.array([np.sum(label_codes == i) for i in range(k)])
    N, p = X.shape

    SST, SSA, SSW = _sum_sq_decomposition(X, label_codes, k, ns)
    dfA, dfW = k - 1, N - k
    MSA, MSW = SSA / dfA, SSW / dfW
    F_obs = MSA / MSW
    R2 = SSA / SST

    rng = np.random.default_rng(seed)
    F_perm = np.empty(n_perm)
    for i in range(n_perm):
        perm_codes = rng.permutation(label_codes)
        _, SSA_p, SSW_p = _sum_sq_decomposition(X, perm_codes, k, ns)
        F_perm[i] = (SSA_p / dfA) / (SSW_p / dfW)
    pval = (1 + np.sum(F_perm >= F_obs)) / (n_perm + 1)

    return {
        "groups": groups, "ns": dict(zip(groups, ns.tolist())), "N": N, "k": k, "p": p,
        "SST": SST, "SSA": SSA, "SSW": SSW, "dfA": dfA, "dfW": dfW, "MSA": MSA, "MSW": MSW,
        "F": F_obs, "R2": R2, "n_perm": n_perm, "pval": pval,
    }


def permdisp(X: np.ndarray, labels: np.ndarray, n_perm: int = 999, seed: int = 42) -> dict:
    groups = sorted(pd.unique(labels))
    centroids = {g: X[labels == g].mean(axis=0) for g in groups}
    z = np.array([np.linalg.norm(x - centroids[labels[i]]) for i, x in enumerate(X)])
    z_mean_by_group = {g: float(z[labels == g].mean()) for g in groups}

    # trace(S_g) = sum(distance^2)/(n_g-1) per group — the exact multivariate
    # identity linking mean squared distance-to-centroid to the trace of that
    # group's own covariance matrix, without ever building the p x p matrix.
    trace_by_group = {}
    for g in groups:
        n_g = np.sum(labels == g)
        trace_by_group[g] = float(np.sum(z[labels == g] ** 2) / (n_g - 1))

    res = permanova(z.reshape(-1, 1), labels, n_perm=n_perm, seed=seed)
    res["z_mean_by_group"] = z_mean_by_group
    res["trace_by_group"] = trace_by_group
    return res


def write_report(res_pa: dict, res_pd: dict, features: list, group_col: str,
                  csv_path: str, alpha: float, report_path: str):
    groups = res_pa["groups"]
    reject_pa = res_pa["pval"] < alpha
    reject_pd = res_pd["pval"] < alpha

    L = []
    L.append(f"# PERMANOVA + PERMDISP — {' vs '.join(groups)}")
    L.append("")
    L.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    L.append(f"Source data: `{csv_path}`")
    L.append(f"Permutations: {res_pa['n_perm']}")
    L.append("")
    L.append("## Setup")
    L.append("")
    L.append(f"- Variables (p={res_pa['p']}): {', '.join(f'`{f}`' for f in features)}")
    L.append(f"- Group (k={res_pa['k']}): `{group_col}`")
    L.append("- Distance: Euclidean on globally standardized features")
    L.append(f"- Significance level: alpha = {alpha}")
    L.append("")
    L.append("## Group sizes")
    L.append("")
    L.append("| Group | n | % of total |")
    L.append("|---|---:|---:|")
    for g in groups:
        n = res_pa["ns"][g]
        L.append(f"| {g} | {n} | {n / res_pa['N'] * 100:.1f}% |")
    L.append(f"| **TOTAL** | **{res_pa['N']}** | **100.0%** |")
    L.append("")
    L.append("## PERMANOVA — centroid differences")
    L.append("")
    L.append("| Source | df | Sum Sq | Mean Sq | Pseudo-F | R2 | p-value |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    L.append(f"| {group_col} | {res_pa['dfA']} | {res_pa['SSA']:.3f} | {res_pa['MSA']:.5f} | "
              f"{res_pa['F']:.4f} | {res_pa['R2']:.4f} | {res_pa['pval']:.4g} |")
    L.append(f"| Residuals | {res_pa['dfW']} | {res_pa['SSW']:.3f} | {res_pa['MSW']:.5f} | | | |")
    L.append(f"| Total | {res_pa['N'] - 1} | {res_pa['SST']:.3f} | | | 1.0000 | |")
    L.append("")
    if reject_pa:
        L.append(f"p-value ({res_pa['pval']:.4g}) < alpha => reject H0: group centroids differ.")
    else:
        L.append(f"p-value ({res_pa['pval']:.4g}) >= alpha => no evidence of centroid differences.")
    L.append("")
    L.append(f"R2 = {res_pa['R2']:.4f}: group membership explains about {res_pa['R2']*100:.1f}% of total")
    L.append("multivariate variance. Unlike the p-value, R2 does not depend on N, so it is the")
    L.append("better measure of whether the effect is substantial rather than merely detectable.")
    L.append("")
    L.append("## PERMDISP — dispersion (intra-group variability) differences")
    L.append("")
    L.append("Mean distance to own group's centroid, and trace(S_g) (mean squared distance to")
    L.append("centroid, computed per group with no pooling).")
    L.append("")
    L.append("| Group | n | Mean distance to centroid | trace(S_g) |")
    L.append("|---|---:|---:|---:|")
    for g in groups:
        L.append(f"| {g} | {res_pd['ns'][g]} | {res_pd['z_mean_by_group'][g]:.4f} | "
                  f"{res_pd['trace_by_group'][g]:.4f} |")
    L.append("")
    L.append("| Source | df | Pseudo-F | p-value |")
    L.append("|---|---:|---:|---:|")
    L.append(f"| {group_col} | {res_pd['dfA']} | {res_pd['F']:.4f} | {res_pd['pval']:.4g} |")
    L.append("")
    if reject_pd:
        L.append(f"p-value ({res_pd['pval']:.4g}) < alpha => reject H0: dispersions differ across groups.")
    else:
        L.append(f"p-value ({res_pd['pval']:.4g}) >= alpha => no evidence of dispersion differences.")
    L.append("")
    L.append("## Overall reading")
    L.append("")
    if reject_pa and reject_pd:
        L.append("Both tests are significant: groups differ in BOTH centroid and dispersion. The")
        L.append("PERMANOVA result should be read cautiously — part of the detected difference may")
        L.append("reflect differing internal variability rather than true centroid separation.")
    elif reject_pa and not reject_pd:
        L.append("PERMANOVA significant, PERMDISP not: the difference is attributable to centroid")
        L.append("separation, not to differing dispersions — a clean interpretation of PERMANOVA.")
    elif not reject_pa and reject_pd:
        L.append("PERMANOVA not significant, PERMDISP significant: groups have similar centroids but")
        L.append("different internal variability. No evidence groups are separated on average.")
    else:
        L.append("Neither test is significant: no evidence of centroid or dispersion differences.")
    L.append("")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "", s)


def main():
    parser = argparse.ArgumentParser(description="PERMANOVA + PERMDISP across groups.")
    parser.add_argument("csv_path")
    parser.add_argument("--group-col", required=True)
    parser.add_argument("--feature-cols", nargs="+", required=True)
    parser.add_argument("--groups", nargs="+", default=None)
    parser.add_argument("--n-perm", type=int, default=999)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--output-dir", default="reports")
    args = parser.parse_args()

    df = pd.read_csv(args.csv_path)
    available = sorted(df[args.group_col].unique())
    selected = args.groups if args.groups else available
    unknown = [g for g in selected if g not in available]
    if unknown:
        raise SystemExit(f"Groups not found: {unknown}\nAvailable: {available}")
    df = df[df[args.group_col].isin(selected)]

    sub = prepare_data(df, args.feature_cols, args.group_col)
    X = sub[args.feature_cols].values
    labels = sub[args.group_col].values

    res_pa = permanova(X, labels, n_perm=args.n_perm)
    res_pd = permdisp(X, labels, n_perm=args.n_perm)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_slug = "_".join(slug(g) for g in sorted(selected))
    report_path = out_dir / f"permanova_{report_slug}_{timestamp}.md"
    write_report(res_pa, res_pd, args.feature_cols, args.group_col, args.csv_path, args.alpha, str(report_path))

    print(f"Groups compared: {selected}")
    print(f"Report saved to: {report_path}")
    print(f"PERMANOVA: F={res_pa['F']:.4f}  R2={res_pa['R2']:.4f}  p={res_pa['pval']:.4g}")
    print(f"PERMDISP : F={res_pd['F']:.4f}  p={res_pd['pval']:.4g}")


if __name__ == "__main__":
    main()
