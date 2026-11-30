"""
Distinct-pattern accumulation curve: a sample-based rarefaction curve (the
same method used for species-accumulation curves in ecology), used to argue
whether a collected sample has "saturated" the space of distinct ways a
category can occur.

Why this exists instead of just plotting trace(S_g) vs subsample size: sample
variance is an UNBIASED estimator at any sample size >= 2, so subsampling
from a fixed pool and recomputing variance will look flat almost immediately
regardless of whether the pool itself under-represents the true population —
it cannot reveal undersampling. What CAN reveal undersampling is a quantity
that only grows or stays flat as you add genuinely new data: here, a greedy
"leader" clustering algorithm processes rows one at a time in random order,
counting a row as a "new pattern" only if its distance to every pattern seen
so far exceeds a threshold tau. Repeated over many random orderings and
averaged, this gives a proper accumulation curve. If it plateaus before
reaching the full sample, that is genuine evidence that additional
observations tend to fall into already-seen patterns.

tau must be chosen (there is no objectively "correct" value) — it is defined
per group as a percentile of that group's own pairwise distances. ALWAYS run
this at multiple percentiles (e.g. 10th/15th/25th) and check the conclusion
(which groups saturate, which don't) is stable across them before trusting
it, rather than picking one threshold and taking the result at face value.

CLI usage:
    python3 accumulation_curve.py data.csv --group-col activity --feature-cols mean std peak rms energy
    python3 accumulation_curve.py data.csv --group-col activity --feature-cols mean std peak rms energy --percentiles 10 15 25 --groups sphereActivity
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from scipy.spatial.distance import pdist

PERCENTILE_COLORS = {10.0: "#4C72B0", 15.0: "#55A868", 25.0: "#C44E52"}
FALLBACK_COLORS = ["#8172B2", "#CCB974", "#64B5CD", "#DD8452"]


def choose_tau(X_g: np.ndarray, percentile: float) -> float:
    d = pdist(X_g, metric="euclidean")
    return float(np.percentile(d, percentile))


def new_pattern_counts(X_ordered: np.ndarray, tau: float) -> np.ndarray:
    n = X_ordered.shape[0]
    counts = np.empty(n, dtype=int)
    reps = np.empty((0, X_ordered.shape[1]))
    n_new = 0
    for i in range(n):
        x = X_ordered[i]
        is_new = reps.shape[0] == 0 or np.linalg.norm(reps - x, axis=1).min() > tau
        if is_new:
            n_new += 1
            reps = np.vstack([reps, x])
        counts[i] = n_new
    return counts


def accumulation_curve(X_g: np.ndarray, tau: float, n_perm: int, seed: int) -> dict:
    n = X_g.shape[0]
    rng = np.random.default_rng(seed)
    all_counts = np.empty((n_perm, n), dtype=int)
    for i in range(n_perm):
        order = rng.permutation(n)
        all_counts[i] = new_pattern_counts(X_g[order], tau)
    return {
        "n": n, "x": np.arange(1, n + 1),
        "mean": all_counts.mean(axis=0),
        "p10": np.percentile(all_counts, 10, axis=0),
        "p90": np.percentile(all_counts, 90, axis=0),
    }


def tail_discovery_rate(curve: dict, tail_frac: float = 0.2) -> float:
    """New patterns found per execution added, in the last fraction of the
    sequence. Near 0 = saturation; near 1 = still undersampled. This is
    computed on a FIXED sample: it describes what happened within the data
    you already have, and extrapolating it to future data assumes future
    observations resemble the tail of this same sample."""
    n = curve["n"]
    cut = max(1, int(n * (1 - tail_frac)))
    added = curve["mean"][-1] - curve["mean"][cut - 1]
    denom = n - cut
    return float(added / denom) if denom > 0 else float("nan")


def plot_curve(group_name: str, curve: dict, percentile: float, tau: float, out_path: Path):
    x, mean, p10, p90, n = curve["x"], curve["mean"], curve["p10"], curve["p90"], curve["n"]
    color = PERCENTILE_COLORS.get(percentile, "#55A868")

    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.fill_between(x, p10, p90, color=color, alpha=0.2, label="10th-90th percentile (permutations)")
    ax.plot(x, mean, "-", color=color, linewidth=2, label="distinct patterns found (mean)")
    ax.plot([1, n], [1, n], "--", color="gray", linewidth=1, label="worst case: every row is a new pattern")

    ax.set_xlabel("Number of observations processed (random order)")
    ax.set_ylabel("Cumulative number of distinct patterns")
    ax.set_title(f"Distinct-pattern accumulation curve — {group_name} (tau = {percentile:.0f}th pct = {tau:.2f})")
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=20, steps=[1, 2, 5, 10]))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=25, steps=[1, 2, 5, 10]))
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_comparison(group_name: str, curves_by_percentile: dict, out_path: Path):
    fig, ax = plt.subplots(figsize=(8, 5.5))
    n = None
    for i, (percentile, curve) in enumerate(sorted(curves_by_percentile.items())):
        n = curve["n"]
        color = PERCENTILE_COLORS.get(percentile, FALLBACK_COLORS[i % len(FALLBACK_COLORS)])
        ax.plot(curve["x"], curve["mean"], "-", color=color, linewidth=2, label=f"tau = {percentile:.0f}th percentile")
    ax.plot([1, n], [1, n], "--", color="gray", linewidth=1, label="worst case: every row is a new pattern")

    ax.set_xlabel("Number of observations processed (random order)")
    ax.set_ylabel("Cumulative number of distinct patterns")
    ax.set_title(f"Distinct-pattern accumulation — tau comparison — {group_name}")
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=20, steps=[1, 2, 5, 10]))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=25, steps=[1, 2, 5, 10]))
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "", s)


def main():
    parser = argparse.ArgumentParser(description="Distinct-pattern accumulation curve per group.")
    parser.add_argument("csv_path")
    parser.add_argument("--group-col", required=True)
    parser.add_argument("--feature-cols", nargs="+", required=True)
    parser.add_argument("--groups", nargs="+", default=None)
    parser.add_argument("--percentiles", type=float, nargs="+", default=[10.0, 15.0, 25.0])
    parser.add_argument("--n-perm", type=int, default=200)
    parser.add_argument("--output-dir", default="accumulation_curves")
    args = parser.parse_args()

    df = pd.read_csv(args.csv_path)
    available = sorted(df[args.group_col].unique())
    selected = args.groups if args.groups else available
    unknown = [g for g in selected if g not in available]
    if unknown:
        raise SystemExit(f"Groups not found: {unknown}\nAvailable: {available}")
    df = df[df[args.group_col].isin(selected)]

    sub = df.dropna(subset=args.feature_cols).copy()
    sub[args.feature_cols] = (sub[args.feature_cols] - sub[args.feature_cols].mean()) / sub[args.feature_cols].std()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for group_name in selected:
        X_g = sub.loc[sub[args.group_col] == group_name, args.feature_cols].values
        curves_by_percentile = {}
        for percentile in args.percentiles:
            tau = choose_tau(X_g, percentile)
            curve = accumulation_curve(X_g, tau, args.n_perm, seed=42)
            rate = tail_discovery_rate(curve)
            final_ratio = curve["mean"][-1] / curve["n"]
            curves_by_percentile[percentile] = curve

            p_tag = f"p{percentile:.0f}"
            png_path = out_dir / f"accumulation_{slug(group_name)}_{p_tag}.png"
            csv_out = out_dir / f"accumulation_{slug(group_name)}_{p_tag}_data.csv"
            plot_curve(group_name, curve, percentile, tau, png_path)
            pd.DataFrame({
                "n_observations_processed": curve["x"],
                "distinct_patterns_mean": curve["mean"],
                "distinct_patterns_p10": curve["p10"],
                "distinct_patterns_p90": curve["p90"],
            }).to_csv(csv_out, index=False)

            results.append({"group": group_name, "percentile": percentile, "n": curve["n"], "tau": tau,
                             "final_count": curve["mean"][-1], "final_ratio": final_ratio, "rate": rate})
            print(f"{group_name} (p{percentile:.0f}): n={curve['n']}  tau={tau:.3f}  "
                  f"final patterns={curve['mean'][-1]:.1f} ({final_ratio*100:.0f}% of n)  "
                  f"tail discovery rate={rate:.2f}  -> {png_path.name}")

        comparison_path = out_dir / f"accumulation_{slug(group_name)}_comparison.png"
        plot_comparison(group_name, curves_by_percentile, comparison_path)
        print(f"  -> tau comparison: {comparison_path.name}")

    report_path = out_dir / "accumulation_report.md"
    pct_str = ", ".join(f"{p:.0f}th" for p in args.percentiles)
    lines = ["# Distinct-pattern accumulation — results", "",
             f"Source data: `{args.csv_path}` — percentiles: {pct_str} — permutations: {args.n_perm}", "",
             "| Group | Percentile | n | tau | Distinct patterns (final) | Final / n | Discovery rate (last 20%) |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for r in results:
        lines.append(f"| {r['group']} | {r['percentile']:.0f}th | {r['n']} | {r['tau']:.3f} | "
                      f"{r['final_count']:.1f} | {r['final_ratio']:.2f} | {r['rate']:.2f} |")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"\nFiles saved to: {out_dir}/")
    print(f"Report: {report_path.name}")


if __name__ == "__main__":
    main()
