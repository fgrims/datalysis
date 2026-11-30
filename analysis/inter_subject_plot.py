"""
Joint figure of the inter-subject variability across datasets -> <out_dir>/inter_subject.{png,pdf}
and the table behind it -> <out_dir>/inter_subject_joint.csv.

Panel A: one point per (dataset, activity) evaluable for the inter-subject PERMANOVA
(reports/inter_subject_full.csv): x = R2_adj with the subjects as groups. Filled marker if the
inter-subject PERMDISP is not significant (the R2 reflects location only), hollow if it is
(the R2 also reflects different inter-subject spread). Marker size ~ subjects used.
Datasets with no evaluable activity get a row with the reason.

Panel B: per dataset, median inter-subject R2_adj over its evaluable activities (bar = min-max)
against the omnibus inter-activity R2_adj (reports/omnibus.csv), with the identity line.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from report import _style

LABEL = {"bimove": "BiMoVE", "pamap2": "PAMAP2", "uci_har": "UCI HAR", "wisdm": "WISDM",
         "usc_had": "USC-HAD", "opportunity": "OPPORTUNITY"}
SHORT = {"ladderActivity": "ladder", "sphereActivity": "sphere", "trashActivity": "trash",
         "pilotActivity": "pilot", "walkingUpstairs": "walkingUp", "walkingDownstairs": "walkingDown"}
# label offsets (points) and alignment, to keep close points readable
OFFSET = {"ladderActivity": (0, -13, "center"), "sphereActivity": (-11, 0, "right"),
          "trashActivity": (11, 0, "left"), "stand": (0, 10, "center"), "sit": (0, -11, "center"),
          "walk": (9, 0, "left"), "lie": (0, 10, "center")}


def collect(datasets: list, alpha: float = 0.05) -> pd.DataFrame:
    rows = []
    for d in datasets:
        t = pd.read_csv(Path(d) / "reports" / "inter_subject_full.csv")
        om = pd.read_csv(Path(d) / "reports" / "omnibus.csv").iloc[0]
        for _, r in t.iterrows():
            ev = bool(r["evaluable"])
            rows.append({"dataset": d, "activity": r["activity"], "n_runs": int(r["n_runs"]),
                         "n_subjects": int(r["n_subjects"]), "evaluable": ev,
                         "subjects_used": int(r["subjects_used"]), "runs_used": int(r["runs_used"]),
                         "R2_adj": r.get("R2_adj") if ev else np.nan,
                         "permanova_p": r.get("permanova_p") if ev else np.nan,
                         "permdisp_p": r.get("permdisp_p") if ev else np.nan,
                         "permdisp_sig": bool(ev and r.get("permdisp_p") < alpha),
                         "omnibus_R2_adj": om["R2_adj"], "omnibus_p": om["permanova_p"]})
    return pd.DataFrame(rows)


def reason(sub: pd.DataFrame) -> str:
    if (sub["n_runs"] <= sub["n_subjects"] + 1).all():
        return "not evaluable: ~1 execution per subject and activity"
    return "not evaluable: no activity with >= 3 subjects having >= 3 executions"


def render(df: pd.DataFrame, datasets: list, path_stem: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(12.5, 5.2), gridspec_kw={"width_ratios": [1.55, 1]})
    size = lambda s: 30 + 6 * s
    rng = np.random.default_rng(0)

    # ---- Panel A
    infos = []
    for i, d in enumerate(datasets):
        y0 = len(datasets) - 1 - i
        c, m = _style(d, i)
        sub = df[df.dataset == d]
        ev = sub[sub.evaluable]
        n_act = len(sub)
        if ev.empty:
            axA.text(0.02, y0, reason(sub), va="center", fontsize=8, color="#777", style="italic")
        else:
            jit = rng.uniform(-0.18, 0.18, len(ev)) if len(ev) > 4 else np.linspace(-0.12, 0.12, len(ev))
            for (_, r), j in zip(ev.iterrows(), jit):
                axA.scatter(r["R2_adj"], y0 + j, s=size(r["subjects_used"]), marker=m,
                            facecolor="white" if r["permdisp_sig"] else c, edgecolor=c, linewidth=1.6, zorder=3)
                if r["activity"] in OFFSET:
                    dx, dy, ha = OFFSET[r["activity"]]
                    axA.annotate(SHORT.get(r["activity"], r["activity"]), (r["R2_adj"], y0 + j),
                                 xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                                 fontsize=7, color="#333")
        s_used = ev["subjects_used"]
        rpp = (ev["runs_used"] / ev["subjects_used"]) if not ev.empty else pd.Series(dtype=float)
        info = f"{len(ev)}/{n_act} act."
        if not ev.empty:
            sr = f"{s_used.min()}" if s_used.min() == s_used.max() else f"{s_used.min()}-{s_used.max()}"
            info += f", {sr} subj., ~{rpp.median():.0f} exec./subj."
        infos.append(info)
    axA.set_yticks(range(len(datasets)))
    axA.set_yticklabels([f"{LABEL.get(d, d)}\n{t}" for d, t in zip(reversed(datasets), reversed(infos))],
                        fontsize=8)
    axA.set_xlim(-0.02, 1.0); axA.set_ylim(-0.6, len(datasets) - 0.4)
    axA.set_xlabel("Inter-subject R²_adj (within each activity)")
    axA.grid(axis="x", alpha=0.25)
    axA.set_title("A  Inter-subject variability per activity", loc="left", fontsize=10)
    leg = [Line2D([], [], marker="o", color="none", mfc="#666", mec="#666", ms=7, label="PERMDISP n.s."),
           Line2D([], [], marker="o", color="none", mfc="white", mec="#666", mew=1.5, ms=7, label="PERMDISP p<0.05")]
    leg += [plt.scatter([], [], s=size(s), marker="o", facecolor="none", edgecolor="#999", label=f"{s} subjects")
            for s in (4, 14, 35)]
    axA.legend(handles=leg, loc="upper left", ncol=1, fontsize=7, framealpha=0.85, edgecolor="#ccc",
               labelspacing=0.9, borderpad=0.8)

    # ---- Panel B
    axB.plot([0, 1], [0, 1], color="#999", lw=0.8, ls="--", zorder=1)
    for i, d in enumerate(datasets):
        c, m = _style(d, i)
        ev = df[(df.dataset == d) & df.evaluable]
        if ev.empty:
            continue
        x = ev["omnibus_R2_adj"].iloc[0]
        med, lo, hi = ev["R2_adj"].median(), ev["R2_adj"].min(), ev["R2_adj"].max()
        axB.vlines(x, lo, hi, color=c, lw=1.5, zorder=2)
        axB.plot(x, med, marker=m, ms=10, color=c, mec="white", ls="", zorder=3)
        axB.annotate(LABEL.get(d, d), (x, med), xytext=(8, -3), textcoords="offset points", fontsize=8, color=c)
    axB.set_xlim(0, 1); axB.set_ylim(0, 1); axB.set_aspect("equal")
    axB.set_xlabel("Inter-activity R²_adj (omnibus)")
    axB.set_ylabel("Inter-subject R²_adj (median, min-max)")
    axB.text(0.04, 0.95, "subject > activity", fontsize=7.5, color="#777", va="top")
    axB.text(0.96, 0.05, "activity > subject", fontsize=7.5, color="#777", ha="right")
    axB.grid(alpha=0.25)
    axB.set_title("B  Subject vs activity", loc="left", fontsize=10)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{path_stem}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


RANGE_NAME = {"sphereActivity": "Sphere Throwing", "trashActivity": "Spaceship Management"}


def _act(a: str) -> str:
    return RANGE_NAME.get(a, a)


def _swarm(v: np.ndarray, dy: float = 0.026, dx: float = 0.08) -> np.ndarray:
    """Beeswarm offsets: each point (in increasing value) takes the offset closest to the centre
    that does not collide with the points already placed."""
    off = np.zeros(len(v))
    for i in range(len(v)):
        for k in range(len(v) + 1):
            for cand in ((0.0,) if k == 0 else (k * dx, -k * dx)):
                if all(abs(v[i] - v[j]) >= dy or abs(cand - off[j]) >= dx * 0.99 for j in range(i)):
                    off[i] = cand
                    break
            else:
                continue
            break
    return off


def _shown(df: pd.DataFrame, datasets: list) -> list:
    return [d for d in datasets if df[(df.dataset == d) & df.evaluable].shape[0] > 0]


def render_strip(df: pd.DataFrame, datasets: list, path_stem: str, permdisp: bool = False) -> None:
    """Vertical dot plot: one point per evaluable activity (x = dataset, y = inter-subject R2_adj),
    short horizontal line + value = median; the least / most separable activity is named.
    permdisp=True: hollow point if inter-subject PERMDISP is p<0.05. Datasets with no evaluable
    activity are left out."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    shown = _shown(df, datasets)
    fig, ax = plt.subplots(figsize=(2.6 * len(shown) + 1.6, 7.0))
    for x, d in enumerate(shown):
        c, m = _style(d, datasets.index(d))
        ev = df[(df.dataset == d) & df.evaluable].sort_values("R2_adj").reset_index(drop=True)
        n = len(ev)
        jit = _swarm(ev["R2_adj"].to_numpy())
        for (_, r), j in zip(ev.iterrows(), jit):
            hollow = permdisp and r["permdisp_sig"]
            ax.scatter(x + j, r["R2_adj"], s=130, marker=m, facecolor="white" if hollow else c,
                       edgecolor=c, linewidth=2.2, zorder=3)
        med = ev["R2_adj"].median()
        ax.hlines(med, x - 0.3, x + 0.3, color=c, lw=3, zorder=2)
        ax.annotate(f"{med:.2f}", (x + 0.3, med), xytext=(5, 0), textcoords="offset points",
                    va="center", fontsize=15, fontweight="bold", color=c)
        if n > 1:
            lo, hi = ev.iloc[0], ev.iloc[-1]
            ax.annotate(f"{_act(hi['activity'])} {hi['R2_adj']:.2f}", (x, hi["R2_adj"]), xytext=(0, 12),
                        textcoords="offset points", ha="center", va="bottom", fontsize=13, color="#222")
            ax.annotate(f"{_act(lo['activity'])} {lo['R2_adj']:.2f}", (x, lo["R2_adj"]), xytext=(0, -12),
                        textcoords="offset points", ha="center", va="top", fontsize=13, color="#222")
    ax.set_xticks(range(len(shown)))
    ax.set_xticklabels([LABEL.get(d, d) for d in shown], fontsize=16)
    ax.tick_params(axis="y", labelsize=14)
    ax.set_xlim(-0.6, len(shown) - 0.4); ax.set_ylim(0, 1)
    ax.set_ylabel("Inter-subject R²_adj (within each activity)", fontsize=16)
    ax.grid(axis="y", alpha=0.25)
    if permdisp:
        ax.legend(handles=[Line2D([], [], marker="o", color="none", mfc="#555", mec="#555", ms=13,
                                  label="PERMDISP not significant (p ≥ 0.05)"),
                           Line2D([], [], marker="o", color="none", mfc="white", mec="#555", mew=2.2, ms=13,
                                  label="PERMDISP significant (p < 0.05)")],
                  loc="upper right", fontsize=14, framealpha=0.95, edgecolor="#bbb", borderpad=0.9,
                  labelspacing=0.9, handletextpad=0.6)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{path_stem}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def render_cleveland(df: pd.DataFrame, datasets: list, path_stem: str) -> None:
    """Horizontal Cleveland dot plot: one row per evaluable activity, grouped by dataset (sorted by
    R2_adj within the group), x = inter-subject R2_adj; dashed line = dataset median."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    shown = _shown(df, datasets)
    rows, gap = [], 0.8
    y = 0.0
    groups = []
    for d in shown:
        ev = df[(df.dataset == d) & df.evaluable].sort_values("R2_adj", ascending=False)
        y0 = y
        for _, r in ev.iterrows():
            rows.append((y, d, r)); y += 1
        groups.append((d, y0, y - 1)); y += gap
    fig, ax = plt.subplots(figsize=(7.5, 0.28 * len(rows) + 0.4 * len(shown) + 1.0))
    for yy, d, r in rows:
        c, m = _style(d, datasets.index(d))
        ax.hlines(yy, 0, r["R2_adj"], color=c, lw=0.8, alpha=0.35, zorder=1)
        ax.scatter(r["R2_adj"], yy, s=45, marker=m, color=c, edgecolor="white", linewidth=0.6, zorder=3)
        ax.annotate(f"{r['R2_adj']:.2f}", (r["R2_adj"], yy), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=7, color="#555")
    for k, (d, y0, y1) in enumerate(groups):
        c, _ = _style(d, datasets.index(d))
        med = df[(df.dataset == d) & df.evaluable]["R2_adj"].median()
        ax.vlines(med, y0 - 0.45, y1 + 0.45, color=c, lw=1.3, ls="--", zorder=2)
        ax.text(1.02, (y0 + y1) / 2, f"{LABEL.get(d, d)}\nmedian {med:.2f}", transform=ax.get_yaxis_transform(),
                va="center", ha="left", fontsize=8.5, color=c, fontweight="bold")
        if k:
            ax.axhline(y0 - (gap + 1) / 2, color="#ccc", lw=0.8)
    ax.set_yticks([r[0] for r in rows])
    ax.set_yticklabels([_act(r[2]["activity"]) for r in rows], fontsize=8)
    ax.set_ylim(y - gap - 0.5, -0.6)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Inter-subject R²_adj (within each activity)")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{path_stem}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def render_range(df: pd.DataFrame, datasets: list, out: Path) -> None:
    render_strip(df, datasets, str(out / "inter_subject_strip"))
    render_strip(df, datasets, str(out / "inter_subject_strip_permdisp"), permdisp=True)
    render_cleveland(df, datasets, str(out / "inter_subject_cleveland"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("datasets", nargs="+")
    ap.add_argument("--out-dir", default="final")
    a = ap.parse_args()
    df = collect(a.datasets)
    out = Path(a.out_dir); out.mkdir(exist_ok=True)
    df.to_csv(out / "inter_subject_joint.csv", index=False)
    render(df, a.datasets, str(out / "inter_subject"))
    render_range(df, a.datasets, out)
    print(f"written {out}/inter_subject.png/.pdf and inter_subject_joint.csv")


if __name__ == "__main__":
    main()
