"""
Final outputs: summary row, class detail, parameters table, matrices and plot data, files.
Spec: see README.md, section "Outputs".
"""

import numpy as np
import pandas as pd

NV = "not evaluable"


def summary_row(name: str, meta: dict, omnibus: dict, pairwise_res: dict, discovery_res: dict) -> dict:
    """One row of the summary table (one dataset)."""
    ps, pairs = pairwise_res["summary"], pairwise_res["pairs"]
    worst = ps["worst_pair"]
    worst_row = next((r for r in pairs if worst and {r["a"], r["b"]} == set(worst)), None)
    ds = discovery_res["summary"]
    stab = [v for v in discovery_res["stability"].values() if v is not None]
    evaluable = ds["median"] is not None
    return {"dataset": name, **meta,
            "R2_adj_omnibus": omnibus["R2_adj"], "p_omnibus": omnibus["pval"],
            "worst_pair": f"{worst[0]} - {worst[1]}" if worst else NV,
            "worst_R2_adj": ps["min_R2_adj"], "median_pair_R2_adj": ps["median_R2_adj"],
            "worst_p_holm": worst_row["p_holm"] if worst_row else None,
            "not_separable": f"{ps['n_not_separable']}/{ps['n_testable']}",
            "ambiguous": f"{ps['n_ambiguous']}/{ps['n_testable']}",
            "discovery_median": ds["median"] if evaluable else NV,
            "discovery_min": ds["min"] if evaluable else NV,
            "discovery_max": ds["max"] if evaluable else NV,
            "discovery_classes": f"{ds['n_used']}/{meta['n_activities']}",
            "spearman_min": min(stab) if stab and evaluable else NV}


def class_detail(discovery_table: pd.DataFrame, class_sizes: dict, ref_percentile: int = 15) -> pd.DataFrame:
    """One row per class (every class in class_sizes): discovery rate at the reference tau with the
    interval over the tau percentiles, n, runs in the last 20%, 'indicative' flag. Classes without
    a discovery value are listed with 'not evaluable'."""
    rows = []
    for g, d in discovery_table.groupby("group"):
        ref = d[d["percentile"] == ref_percentile].iloc[0]
        rows.append({"group": g, "n": int(ref["n"]), "n_tail": int(ref["n_tail"]), "rate": ref["rate"],
                     "rate_lo": d["rate"].min(), "rate_hi": d["rate"].max(), "indicative": bool(ref["indicative"])})
    det = pd.DataFrame(rows, columns=["group", "n", "n_tail", "rate", "rate_lo", "rate_hi", "indicative"])
    sizes = pd.DataFrame({"group": list(class_sizes), "n_all": [int(v) for v in class_sizes.values()]})
    out = sizes.merge(det, on="group", how="outer").sort_values("group", ignore_index=True)
    out["n"] = out["n"].fillna(out["n_all"]).astype(int)
    out = out.drop(columns="n_all")
    for c in ("rate", "rate_lo", "rate_hi", "n_tail", "indicative"):
        out[c] = out[c].astype(object).where(out[c].notna(), NV)
    return out[["group", "n", "n_tail", "rate", "rate_lo", "rate_hi", "indicative"]]


DEFAULT_PARAMS = {  # documented defaults (see README.md, "Parameters")
    "n_perm": 9999, "seed": 42, "min_n_pair": 3, "alpha": 0.05, "n_orders": 1000,
    "tau_percentiles": "10/15/25", "min_n_class": 20, "min_runs_inter": 3, "min_subjects": 3,
    "min_n_disc_intra": 20, "min_duration_s": "none"}
PARAM_DESCRIPTIONS = {
    "n_perm": "PERMANOVA/PERMDISP permutations", "seed": "random seed", "min_n_pair": "minimum executions per group in a pair",
    "alpha": "level for Holm correction and flags", "n_orders": "random orderings (discovery rate)",
    "tau_percentiles": "distance percentiles used for tau", "min_n_class": "minimum executions per class in the discovery summary",
    "min_runs_inter": "minimum executions per subject (inter-subject)", "min_subjects": "minimum subjects per activity",
    "min_n_disc_intra": "minimum executions per cell (intra-subject discovery)", "min_duration_s": "minimum duration of an execution"}


def parameters_table(used: dict) -> pd.DataFrame:
    """Parameters with the value actually used (default where not overridden)."""
    vals = {**DEFAULT_PARAMS, **used}
    return pd.DataFrame([{"parameter": k, "value": vals[k], "description": PARAM_DESCRIPTIONS[k]} for k in DEFAULT_PARAMS])


def pair_matrix(pairs: list, alpha: float = 0.05) -> dict:
    """Symmetric matrix of the pairwise R2_adj (NaN on the diagonal and for untestable pairs) and a
    matrix of symbols: N not separable after Holm, A ambiguous (PERMDISP), U p not reachable,
    x untestable."""
    classes = sorted({c for p in pairs for c in (p["a"], p["b"])})
    k = {c: i for i, c in enumerate(classes)}
    r2 = np.full((len(classes), len(classes)), np.nan)
    sym = np.full((len(classes), len(classes)), "", dtype=object)
    for p in pairs:
        i, j = k[p["a"]], k[p["b"]]
        if not p["testable"]:
            s = "x"
        else:
            r2[i, j] = r2[j, i] = p["R2_adj"]
            s = ("N" if p["p_holm"] >= alpha else "") + ("A" if p["ambiguous"] else "") + \
                ("U" if p["p_reachable"] is False else "")
        sym[i, j] = sym[j, i] = s
    return {"classes": classes, "r2adj": r2, "symbols": sym}


PLANES = ("omnibus", "worst_pair", "median_pair", "best_pair")


def best_pair(pairs: pd.DataFrame) -> dict:
    """Testable pair with the highest R2_adj: names, R2_adj and Holm p."""
    t = pairs[pairs["testable"].astype(str) == "True"].dropna(subset=["R2_adj"])
    if t.empty:
        return {"best_pair": NV, "best_R2_adj": None, "best_p_holm": None}
    r = t.loc[t["R2_adj"].astype(float).idxmax()]
    return {"best_pair": f"{r['a']} - {r['b']}", "best_R2_adj": float(r["R2_adj"]), "best_p_holm": float(r["p_holm"])}


def plane_points(summary_rows: list, alpha: float = 0.05) -> dict:
    """Data of the four planes. y = coverage = 1 - discovery rate (bar from 1-max to 1-min).
    x = omnibus / worst-pair / median-pair / best-pair R2_adj. Filled when p < alpha (omnibus p,
    Holm p of the worst or best pair); the median pair has no test and is always filled.
    Datasets without a discovery value are excluded."""
    out = {k: [] for k in PLANES}
    excluded = []
    for r in summary_rows:
        if r["discovery_median"] == NV:
            excluded.append(r["dataset"])
            continue
        y = {"y": 1 - r["discovery_median"], "y_lo": 1 - r["discovery_max"], "y_hi": 1 - r["discovery_min"]}
        sig = lambda p: bool(p is not None and not pd.isna(p) and p < alpha)
        xs = {"omnibus": (r["R2_adj_omnibus"], sig(r["p_omnibus"])),
              "worst_pair": (r["worst_R2_adj"], sig(r["worst_p_holm"])),
              "median_pair": (r["median_pair_R2_adj"], True),
              "best_pair": (r.get("best_R2_adj"), sig(r.get("best_p_holm")))}
        for k, (x, filled) in xs.items():
            if x is not None and not pd.isna(x):
                out[k].append({"dataset": r["dataset"], "x": x, "filled": filled, **y})
    out["excluded"] = excluded
    return out


STYLE = {"bimove": ("#D55E00", "o"), "pamap2": ("#0072B2", "s"), "uci_har": ("#009E73", "D"),
         "wisdm": ("#CC79A7", "v"), "usc_had": ("#E69F00", "p"), "opportunity": ("#1B4F72", "h")}
_EXTRA = [("#555555", "o"), ("#8E44AD", "s"), ("#117A65", "D")]


def _style(name: str, k: int):
    return STYLE.get(name, _EXTRA[k % len(_EXTRA)])


def render_heatmap(matrix: dict, path: str, title: str = "") -> None:
    """Heatmap of the pairwise R2_adj with the flag symbols written in the cells."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(matrix["classes"])
    size = max(4.5, 0.42 * n + 2)
    fig, ax = plt.subplots(figsize=(size, size * 0.9))
    im = ax.imshow(matrix["r2adj"], cmap="viridis")
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(matrix["classes"], rotation=90, fontsize=7); ax.set_yticklabels(matrix["classes"], fontsize=7)
    if n <= 20:
        for i in range(n):
            for j in range(n):
                if matrix["symbols"][i, j]:
                    ax.text(j, i, matrix["symbols"][i, j], ha="center", va="center", fontsize=6, color="white")
    fig.colorbar(im, ax=ax, label="pairwise R²_adj")
    ax.set_title((title + "\n" if title else "") + "N = not separable after Holm, A = ambiguous,\nU = p not reachable, x = not testable",
                 fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plane_labels() -> dict:
    return {"omnibus": r"Omnibus $R^2_{\mathrm{adj}}$",
            "worst_pair": r"Worst-pair $R^2_{\mathrm{adj}}$",
            "median_pair": r"Median pair $R^2_{\mathrm{adj}}$",
            "best_pair": r"Best-pair $R^2_{\mathrm{adj}}$",
            "ylabel": "Coverage"}


def shared_xlim(points: dict) -> tuple:
    """x range covering every point of every plane, with a 5% margin, so all planes share it."""
    xs = [p["x"] for k in PLANES for p in points[k]] + [0.0]
    lo, hi = min(xs), max(xs)
    pad = 0.05 * (hi - lo or 1)
    return lo - pad, hi + pad


def render_plane(points: dict, summary_rows: list, key: str, path: str, xlim: tuple = None) -> None:
    """One plane: R2_adj of type `key` (see PLANES) against coverage. The y range is shared
    by all planes so the images can be compared side by side; pass xlim to share x too."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    n_of = {r["dataset"]: r.get("n_runs") for r in summary_rows}
    every = [p for k in PLANES for p in points[k]]
    fig, ax = plt.subplots(figsize=(6, 5))
    lab = plane_labels()
    order = [p["dataset"] for p in points["omnibus"]]
    for p in points[key]:
        c, m = _style(p["dataset"], order.index(p["dataset"]) if p["dataset"] in order else 0)
        ax.vlines(p["x"], p["y_lo"], p["y_hi"], color=c, lw=1.5)
        ax.plot(p["x"], p["y"], marker=m, ms=10, mfc=c if p["filled"] else "white", mec=c, mew=1.8, ls="")
    if every:
        lo, hi = min(p["y_lo"] for p in every), max(p["y_hi"] for p in every)
        pad = 0.05 * (hi - lo or 1)
        ax.set_ylim(lo - pad, 1.0)  # coverage tops at 1: the free band above the data holds the legend
    if xlim is not None:
        ax.set_xlim(*xlim)
    ax.axvline(0, color="#999", lw=0.6, ls=":"); ax.grid(alpha=0.2)
    ax.set_xlabel(lab[key]); ax.set_ylabel(lab["ylabel"])
    handles = [Line2D([], [], marker=_style(d, k)[1], color="none", mfc=_style(d, k)[0], mec=_style(d, k)[0], ms=7,
                      label=d + (f" (n={n_of[d]})" if n_of.get(d) else ""))
               for k, d in enumerate(order)]
    if handles:
        ax.legend(handles=handles, loc="upper right", fontsize=8, framealpha=0.35, facecolor="white",
                  edgecolor="#ccc", handletextpad=0.3, labelspacing=0.4)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def render_combined(points: dict, summary_rows: list, path: str, xlim: tuple = None) -> None:
    """All four planes in one image. Each dataset is a horizontal segment at its coverage, from the
    worst to the best pair R2_adj, with a tick at the median pair and a star at the omnibus value.
    Colour = dataset, marker = kind of R2_adj; the coverage bar is drawn at the omnibus value.
    Significance (filled/open) is not shown here."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    n_of = {r["dataset"]: r.get("n_runs") for r in summary_rows}
    order = [p["dataset"] for p in points["omnibus"]]
    at = {k: {p["dataset"]: p for p in points[k]} for k in PLANES}
    kind = {"worst_pair": ("<", "Worst pair"), "median_pair": ("|", "Median pair"),
            "best_pair": (">", "Best pair"), "omnibus": ("*", "Omnibus")}
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for k, d in enumerate(order):
        c = _style(d, k)[0]
        o = at["omnibus"][d]
        ax.vlines(o["x"], o["y_lo"], o["y_hi"], color=c, lw=1.2, alpha=0.35)
        if d in at["worst_pair"] and d in at["best_pair"]:
            ax.hlines(o["y"], at["worst_pair"][d]["x"], at["best_pair"][d]["x"], color=c, lw=2.2, alpha=0.8)
        for key, (m, _) in kind.items():
            if d in at[key]:
                ax.plot(at[key][d]["x"], o["y"], marker=m, ms=14 if m == "*" else 9, mew=2 if m == "|" else 1,
                        color=c, mec="white" if m != "|" else c, ls="", zorder=4 if m == "*" else 3)
    every = [p for k in PLANES for p in points[k]]
    if every:
        lo, hi = min(p["y_lo"] for p in every), max(p["y_hi"] for p in every)
        ax.set_ylim(lo - 0.05 * (hi - lo or 1), 1.0)
    if xlim is not None:
        ax.set_xlim(*xlim)
    ax.axvline(0, color="#999", lw=0.6, ls=":"); ax.grid(alpha=0.2)
    ax.set_xlabel(r"$R^2_{\mathrm{adj}}$"); ax.set_ylabel(plane_labels()["ylabel"])
    ds = [Line2D([], [], color=_style(d, k)[0], lw=2.2, label=d + (f" (n={n_of[d]})" if n_of.get(d) else ""))
          for k, d in enumerate(order)]
    mk = [Line2D([], [], marker=m, color="#444", mec="white" if m != "|" else "#444", mew=2 if m == "|" else 1,
                 ms=12 if m == "*" else 8, ls="", label=lab) for m, lab in kind.values()]
    if ds:
        leg = ax.legend(handles=ds, loc="upper right", fontsize=8, framealpha=0.35, facecolor="white",
                        edgecolor="#ccc", handlelength=1.5, labelspacing=0.4)
        ax.add_artist(leg)
        ax.legend(handles=mk, loc="lower left", fontsize=8, framealpha=0.35, facecolor="white",
                  edgecolor="#ccc", handletextpad=0.3, labelspacing=0.4)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run_dataset(dataset_dir: str, activity_col: str = "activity", subject_col: str = "user",
                n_perm: int = 9999, n_orders: int = 1000, seed: int = 42, min_n_pair: int = 3,
                min_n_class: int = 20, min_runs_inter: int = 3, min_subjects: int = 3,
                min_n_disc_intra: int = 20, min_duration_s: float = None) -> dict:
    """All analyses for one dataset folder; writes <dataset_dir>/reports/ and returns the summary row.
    Reads scalar_metrics_wide.csv (one row per execution). min_duration_s optionally drops executions
    shorter than that (durations from scalar_metrics.csv)."""
    import tempfile
    from pathlib import Path

    import discovery
    import pairwise
    import subject
    from pairwise import adjusted_r2
    from permanova import permanova, prepare_data

    d = Path(dataset_dir)
    out = d / "reports"
    out.mkdir(exist_ok=True)
    wide = pd.read_csv(d / "scalar_metrics_wide.csv")
    if min_duration_s is not None:
        long = pd.read_csv(d / "scalar_metrics.csv", usecols=["user", "execution", "activity", "duration_s"])
        dur = long.groupby(["user", "execution", "activity"])["duration_s"].median().reset_index()
        wide = wide.merge(dur, on=["user", "execution", "activity"], how="left")
        wide = wide[wide["duration_s"] >= min_duration_s].drop(columns="duration_s")
    feats = [c for c in wide.columns if c not in ("user", "execution", "activity")]

    with tempfile.TemporaryDirectory() as tmp:
        csv = str(Path(tmp) / "wide.csv")
        wide.to_csv(csv, index=False)
        df = prepare_data(wide, feats, activity_col)
        X, labels = df[feats].values, df[activity_col].values

        pa = permanova(X, labels, n_perm=n_perm, seed=seed)
        omnibus = {"R2": pa["R2"], "R2_adj": adjusted_r2(pa["R2"], n=pa["N"], g=pa["k"]), "pval": pa["pval"]}
        pw = pairwise.pairwise_permanova(X, labels, n_perm=n_perm, seed=seed, min_n=min_n_pair)
        disc = discovery.run(csv, activity_col, feats, n_orders=n_orders, min_n=min_n_class, seed=seed)
        sub = subject.run(csv, activity_col, subject_col, feats, min_runs=min_runs_inter, min_subjects=min_subjects,
                          min_n_disc=min_n_disc_intra, n_perm=n_perm, n_orders=n_orders, seed=seed)

    meta = {"n_runs": int(len(df)), "n_subjects": int(df[subject_col].nunique()),
            "n_activities": int(df[activity_col].nunique()), "p_features": len(feats)}
    row = summary_row(d.name, meta, omnibus, pw, disc)

    pd.DataFrame([row]).to_csv(out / "summary.csv", index=False)
    class_detail(disc["table"], df[activity_col].value_counts().to_dict()).to_csv(out / "classes.csv", index=False)
    pd.DataFrame(pw["pairs"]).to_csv(out / "pairs.csv", index=False)
    render_heatmap(pair_matrix(pw["pairs"]), str(out / "pairs_heatmap.png"), title=d.name)
    sub["inter"].to_csv(out / "inter_subject.csv", index=False)
    sub["intra_discovery"].to_csv(out / "intra_discovery.csv", index=False)
    sub["coverage"].to_csv(out / "coverage.csv", index=False)
    parameters_table({"n_perm": n_perm, "seed": seed, "min_n_pair": min_n_pair, "n_orders": n_orders,
                      "min_n_class": min_n_class, "min_runs_inter": min_runs_inter, "min_subjects": min_subjects,
                      "min_n_disc_intra": min_n_disc_intra,
                      "min_duration_s": min_duration_s if min_duration_s is not None else "none"}
                     ).to_csv(out / "params.csv", index=False)
    return row


def build_final(dataset_dirs: list, out_dir: str = "final") -> list:
    """Gather <dataset>/reports/summary.csv of every dataset into out_dir: summary.csv (all
    datasets, plus the best pair from reports/pairs.csv), params.csv (from the first dataset) and
    plane_<omnibus|worst_pair|median_pair|best_pair>.png (one image per plane); shared_axes/ holds
    the same four with one common x range, plus plane_combined.png (all four in one image)."""
    from pathlib import Path

    rows = []
    for d in dataset_dirs:
        r = pd.read_csv(Path(d) / "reports" / "summary.csv").iloc[0].to_dict()
        r.update(best_pair(pd.read_csv(Path(d) / "reports" / "pairs.csv")))
        rows.append(r)
    for r in rows:  # CSV turns 'not evaluable' columns into text: restore numbers where possible
        for k, v in list(r.items()):
            if isinstance(v, str) and v != NV:
                try:
                    r[k] = float(v)
                except ValueError:
                    pass
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
    pd.read_csv(Path(dataset_dirs[0]) / "reports" / "params.csv").to_csv(out / "params.csv", index=False)
    pts = plane_points(rows)
    for k in PLANES:
        render_plane(pts, rows, k, str(out / f"plane_{k}.png"))
    shared = out / "shared_axes"  # same x and y range in every image, plus all four in one
    shared.mkdir(exist_ok=True)
    xl = shared_xlim(pts)
    for k in PLANES:
        render_plane(pts, rows, k, str(shared / f"plane_{k}.png"), xlim=xl)
    render_combined(pts, rows, str(shared / "plane_combined.png"), xlim=xl)
    return rows


def main():
    import argparse

    ap = argparse.ArgumentParser(description="Final outputs of the variability analysis.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="all analyses for dataset folders; writes <dataset>/reports/")
    r.add_argument("dataset_dirs", nargs="+")
    r.add_argument("--n-perm", type=int, default=9999)
    r.add_argument("--n-orders", type=int, default=1000)
    r.add_argument("--seed", type=int, default=42)
    r.add_argument("--min-n-pair", type=int, default=3)
    r.add_argument("--min-n-class", type=int, default=20)
    r.add_argument("--min-runs-inter", type=int, default=3)
    r.add_argument("--min-subjects", type=int, default=3)
    r.add_argument("--min-n-disc-intra", type=int, default=20)
    r.add_argument("--min-duration-s", type=float, default=None)
    f = sub.add_parser("final", help="gather the dataset summaries into final/")
    f.add_argument("dataset_dirs", nargs="+")
    f.add_argument("--out-dir", default="final")
    a = ap.parse_args()
    if a.cmd == "run":
        for d in a.dataset_dirs:
            row = run_dataset(d, n_perm=a.n_perm, n_orders=a.n_orders, seed=a.seed, min_n_pair=a.min_n_pair,
                              min_n_class=a.min_n_class, min_runs_inter=a.min_runs_inter,
                              min_subjects=a.min_subjects,
                              min_n_disc_intra=a.min_n_disc_intra, min_duration_s=a.min_duration_s)
            print(f"{d}: done ({row['n_runs']} runs) -> {d}/reports/")
    else:
        build_final(a.dataset_dirs, a.out_dir)
        print(f"final outputs written to {a.out_dir}/")


if __name__ == "__main__":
    main()
