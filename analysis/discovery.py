"""
Tail discovery rate per class, with orderings, tau stability and class summary.
Protocol: see README.md, section "Methodology".
Builds on accumulation_curve.py (leader algorithm, tau choice).
"""

import numpy as np

from accumulation_curve import choose_tau, new_pattern_counts, tail_discovery_rate


def tail_rate(counts, tail_frac: float = 0.2) -> float:
    """Tail discovery rate of ONE ordering: counts[i] = distinct patterns after i+1 runs."""
    counts = np.asarray(counts)
    return tail_discovery_rate({"n": len(counts), "mean": counts}, tail_frac)


def class_discovery(X_g: np.ndarray, percentiles=(10, 15, 25), n_orders: int = 1000, seed: int = 42,
                    tail_frac: float = 0.2) -> dict:
    """Tail discovery rate of one class at each tau percentile. 'rate' is the rate on the mean
    curve over n_orders random orderings (equal to the mean of the per-ordering rates);
    rate_p10/rate_p90 are percentiles of the per-ordering rates (uncertainty from the ordering)."""
    n = X_g.shape[0]
    out = {"n": n, "n_tail": n - max(1, int(n * (1 - tail_frac))) , "by_percentile": {}}
    for pct in percentiles:
        tau = choose_tau(X_g, pct)
        rng = np.random.default_rng(seed)
        rates = np.empty(n_orders)
        for i in range(n_orders):
            rates[i] = tail_rate(new_pattern_counts(X_g[rng.permutation(n)], tau), tail_frac)
        out["by_percentile"][pct] = {"tau": tau, "rate": float(rates.mean()), "rates": rates,
                                     "rate_p10": float(np.percentile(rates, 10)),
                                     "rate_p90": float(np.percentile(rates, 90))}
    return out


def rank_stability(rates_by_tau: dict) -> dict:
    """Spearman correlation between the class orderings by discovery rate at each pair of tau
    percentiles. rates_by_tau = {percentile: {class: rate}}. None when fewer than 3 classes."""
    from itertools import combinations

    from scipy.stats import spearmanr

    out = {}
    for t1, t2 in combinations(sorted(rates_by_tau), 2):
        classes = sorted(set(rates_by_tau[t1]) & set(rates_by_tau[t2]))
        if len(classes) < 3:
            out[(t1, t2)] = None
            continue
        out[(t1, t2)] = float(spearmanr([rates_by_tau[t1][c] for c in classes],
                                        [rates_by_tau[t2][c] for c in classes]).statistic)
    return out


def summarize_classes(rates: dict, ns: dict, min_n: int = 20) -> dict:
    """Dataset-level summary: median with min-max over the classes with n >= min_n.
    Classes below the threshold are 'indicative' and excluded from the summary."""
    used = [c for c in rates if ns[c] >= min_n]
    vals = [rates[c] for c in used]
    return {"median": float(np.median(vals)) if vals else None,
            "min": min(vals) if vals else None, "max": max(vals) if vals else None,
            "n_used": len(used), "n_total": len(rates),
            "indicative": [c for c in rates if ns[c] < min_n]}


def run(csv_path: str, group_col: str, feature_cols: list, groups: list = None,
        percentiles=(10, 15, 25), n_orders: int = 1000, min_n: int = 20, seed: int = 42,
        output_csv: str = None) -> dict:
    """Per-class tail discovery rate on a wide CSV. The global z-score (dropna + standardize)
    is computed on the WHOLE dataset before any group filtering. Classes with n<2 get no value.
    Summary and stability are computed at the reference tau (15th percentile) and across tau,
    over the classes with n >= min_n."""
    import pandas as pd

    from permanova import prepare_data

    df = prepare_data(pd.read_csv(csv_path), feature_cols, group_col)
    available = sorted(df[group_col].unique())
    selected = [g for g in (groups or available) if g in available]
    rows, ns = [], {}
    for g in selected:
        X_g = df.loc[df[group_col] == g, feature_cols].values
        if X_g.shape[0] < 2:
            continue
        res = class_discovery(X_g, percentiles=percentiles, n_orders=n_orders, seed=seed)
        ns[g] = res["n"]
        for pct, v in res["by_percentile"].items():
            rows.append({"group": g, "percentile": pct, "tau": v["tau"], "n": res["n"], "n_tail": res["n_tail"],
                         "rate": v["rate"], "rate_p10": v["rate_p10"], "rate_p90": v["rate_p90"],
                         "indicative": res["n"] < min_n})
    table = pd.DataFrame(rows)
    ref = 15 if 15 in percentiles else sorted(percentiles)[len(percentiles) // 2]
    summary = summarize_classes({r["group"]: r["rate"] for r in rows if r["percentile"] == ref}, ns, min_n)
    evaluable = {g for g, n in ns.items() if n >= min_n}
    stability = rank_stability({pct: {r["group"]: r["rate"] for r in rows
                                      if r["percentile"] == pct and r["group"] in evaluable}
                                for pct in percentiles})
    if output_csv:
        table.to_csv(output_csv, index=False)
    return {"table": table, "summary": summary, "stability": stability}


def main():
    import argparse

    ap = argparse.ArgumentParser(description="Tail discovery rate per class (tau 10/15/25, orderings, stability).")
    ap.add_argument("csv_path")
    ap.add_argument("--group-col", required=True)
    ap.add_argument("--feature-cols", nargs="+", required=True)
    ap.add_argument("--groups", nargs="+", default=None)
    ap.add_argument("--percentiles", type=float, nargs="+", default=[10, 15, 25])
    ap.add_argument("--n-orders", type=int, default=1000)
    ap.add_argument("--min-n", type=int, default=20, help="minimum runs per class to enter the dataset summary")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output-csv", default="discovery_by_class.csv")
    a = ap.parse_args()
    res = run(a.csv_path, a.group_col, a.feature_cols, a.groups, tuple(a.percentiles), a.n_orders,
              a.min_n, a.seed, a.output_csv)
    print(res["summary"])
    print("Spearman across tau:", res["stability"])
    print(f"Per-class table written to {a.output_csv}")


if __name__ == "__main__":
    main()
