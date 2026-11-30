"""
Self-test for report.py (summary row, class detail, parameters table, plot data, file layout),
synthetic inputs built by hand. Tests the DATA that goes into each row/point, not the pixels.
Spec: see README.md, section "Outputs".

Run: python3 verify_report.py   (prints ALL TESTS OK, exits non-zero on failure)
"""

import sys as _sys
from pathlib import Path as _Path

# The analysis modules live in ../analysis and import each other by flat name.
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "analysis"))


import sys

import numpy as np
import pandas as pd

import report

RESULTS = []
NV = "not evaluable"


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(f"TEST {name} {'OK' if cond else 'FAILED'} {detail}".rstrip())


META = {"n_runs": 100, "n_subjects": 9, "n_activities": 3, "p_features": 45}
OMNI = {"R2": 0.12, "R2_adj": 0.10, "pval": 0.001}


def _pairwise():
    pairs = [{"a": "x", "b": "y", "testable": True, "R2_adj": 0.05, "p_holm": 0.20, "ambiguous": True},
             {"a": "x", "b": "z", "testable": True, "R2_adj": 0.30, "p_holm": 0.01, "ambiguous": False},
             {"a": "y", "b": "z", "testable": True, "R2_adj": 0.10, "p_holm": 0.02, "ambiguous": False}]
    summ = {"n_testable": 3, "n_untestable": 0, "n_not_separable": 1, "n_ambiguous": 1,
            "worst_pair": ("x", "y"), "min_R2_adj": 0.05, "median_R2_adj": 0.10}
    return {"pairs": pairs, "summary": summ}


def _discovery(summary, stability):
    return {"table": pd.DataFrame(), "summary": summary, "stability": stability}


def test_summary_row():
    disc = _discovery({"median": 0.15, "min": 0.07, "max": 0.21, "n_used": 4, "n_total": 4, "indicative": []},
                      {(10, 15): 1.0, (10, 25): 0.8, (15, 25): 0.8})
    r = report.summary_row("bimove", {**META, "n_activities": 4}, OMNI, _pairwise(), disc)
    exp = {"dataset": "bimove", "n_runs": 100, "n_subjects": 9, "n_activities": 4, "p_features": 45,
           "R2_adj_omnibus": 0.10, "p_omnibus": 0.001, "worst_pair": "x - y", "worst_R2_adj": 0.05,
           "median_pair_R2_adj": 0.10, "worst_p_holm": 0.20, "not_separable": "1/3", "ambiguous": "1/3",
           "discovery_median": 0.15, "discovery_min": 0.07, "discovery_max": 0.21, "discovery_classes": "4/4",
           "spearman_min": 0.8}
    bad = {k: (r.get(k), v) for k, v in exp.items() if r.get(k) != v and not (isinstance(v, float) and abs(r.get(k, 1e9) - v) < 1e-12)}
    check("1a - summary row: every field of the agreed layout, from hand-built inputs", not bad, f"mismatches={bad}")

    # 18 activities, but only 16 have a discovery value (two have a single run): the total stays 18
    nv = report.summary_row("pamap2", {**META, "n_activities": 18}, OMNI, _pairwise(),
                            _discovery({"median": None, "min": None, "max": None, "n_used": 0, "n_total": 16,
                                        "indicative": ["a"] * 16}, {}))
    check("1b - no evaluable class (PAMAP2-like): discovery fields and Spearman are 'not evaluable', classes 0/18",
          (nv["discovery_median"], nv["discovery_min"], nv["discovery_max"], nv["spearman_min"], nv["discovery_classes"])
          == (NV, NV, NV, NV, "0/18"), f"row={[nv['discovery_median'], nv['spearman_min'], nv['discovery_classes']]}")


def test_class_detail():
    disc = pd.DataFrame([
        {"group": "a", "percentile": 10, "n": 113, "n_tail": 23, "rate": 0.18, "indicative": False},
        {"group": "a", "percentile": 15, "n": 113, "n_tail": 23, "rate": 0.15, "indicative": False},
        {"group": "a", "percentile": 25, "n": 113, "n_tail": 23, "rate": 0.12, "indicative": False},
        {"group": "b", "percentile": 10, "n": 6, "n_tail": 2, "rate": 0.50, "indicative": True},
        {"group": "b", "percentile": 15, "n": 6, "n_tail": 2, "rate": 0.40, "indicative": True},
        {"group": "b", "percentile": 25, "n": 6, "n_tail": 2, "rate": 0.30, "indicative": True}])
    t = report.class_detail(disc, {"a": 113, "b": 6, "c": 12}).set_index("group")
    a, b = t.loc["a"], t.loc["b"]
    check("2a - class a: rate at tau 15 = 0.15, interval 0.12-0.18 over tau 10/15/25, n=113, tail 23, not indicative",
          (a["rate"], a["rate_lo"], a["rate_hi"], a["n"], a["n_tail"], bool(a["indicative"]))
          == (0.15, 0.12, 0.18, 113, 23, False), f"row={a.tolist()}")
    check("2b - class b (6 runs) is marked indicative, keeps its values", bool(b["indicative"]) and b["rate"] == 0.40)
    check("2c - class c has no discovery value: still listed with its n, discovery fields 'not evaluable'",
          t.loc["c", "rate"] == NV and t.loc["c", "n"] == 12 and list(t.index) == ["a", "b", "c"])


def test_parameters_table():
    t = report.parameters_table({}).set_index("parameter")["value"]
    expected = {"n_perm": 9999, "seed": 42, "min_n_pair": 3, "alpha": 0.05, "n_orders": 1000,
                "tau_percentiles": "10/15/25", "min_n_class": 20, "min_runs_inter": 3, "min_subjects": 3,
                "min_n_disc_intra": 20, "min_duration_s": "none"}
    bad = {k: t.get(k) for k, v in expected.items() if t.get(k) != v}
    check("3a - documented defaults (9999 perms, seed 42, pair n>=3, 1000 orderings, n>=20, 3/3/20, no min duration)",
          not bad and list(t.index) == list(expected), f"bad={bad}")
    t2 = report.parameters_table({"n_perm": 999, "min_duration_s": 1.0}).set_index("parameter")["value"]
    check("3b - values actually used override the defaults", t2["n_perm"] == 999 and t2["min_duration_s"] == 1.0 and t2["seed"] == 42)


def test_pair_matrix():
    pairs = [{"a": "x", "b": "y", "testable": True, "R2_adj": 0.05, "p_holm": 0.20, "ambiguous": True, "p_reachable": True},
             {"a": "x", "b": "z", "testable": True, "R2_adj": 0.30, "p_holm": 0.01, "ambiguous": False, "p_reachable": True},
             {"a": "y", "b": "z", "testable": False, "R2_adj": None, "p_holm": None, "ambiguous": None, "p_reachable": None},
             {"a": "x", "b": "w", "testable": True, "R2_adj": 0.02, "p_holm": 0.9, "ambiguous": False, "p_reachable": False}]
    m = report.pair_matrix(pairs)
    i = {c: k for k, c in enumerate(m["classes"])}
    check("4a - classes sorted, matrix symmetric, R2_adj in the right cells, NaN on the diagonal and for untestable pairs",
          m["classes"] == ["w", "x", "y", "z"] and m["r2adj"][i["x"], i["y"]] == 0.05 and m["r2adj"][i["y"], i["x"]] == 0.05
          and m["r2adj"][i["x"], i["z"]] == 0.30 and np.isnan(m["r2adj"][i["y"], i["z"]]) and np.isnan(m["r2adj"][i["x"], i["x"]]))
    sym = lambda a, b: m["symbols"][i[a], i[b]]
    check("4b - symbols: N not separable after Holm, A ambiguous, U p unreachable, x untestable, '' otherwise",
          (sym("x", "y"), sym("x", "z"), sym("y", "z"), sym("x", "w")) == ("NA", "", "x", "NU"),
          f"got={(sym('x', 'y'), sym('x', 'z'), sym('y', 'z'), sym('x', 'w'))}")


def test_plane_points():
    rows = [{"dataset": "bimove", "R2_adj_omnibus": 0.10, "p_omnibus": 0.001, "worst_R2_adj": 0.05, "worst_p_holm": 0.20,
             "median_pair_R2_adj": 0.07, "best_R2_adj": 0.12, "best_p_holm": 0.001,
             "discovery_median": 0.15, "discovery_min": 0.07, "discovery_max": 0.21},
            {"dataset": "usc_had", "R2_adj_omnibus": 0.40, "p_omnibus": 0.001, "worst_R2_adj": 0.06, "worst_p_holm": 0.001,
             "median_pair_R2_adj": 0.30, "best_R2_adj": 0.80, "best_p_holm": 0.20,
             "discovery_median": 0.09, "discovery_min": 0.06, "discovery_max": 0.15},
            {"dataset": "pamap2", "R2_adj_omnibus": 0.30, "p_omnibus": 0.001, "worst_R2_adj": -0.05, "worst_p_holm": 0.9,
             "median_pair_R2_adj": 0.2, "best_R2_adj": 0.9, "best_p_holm": 0.001,
             "discovery_median": NV, "discovery_min": NV, "discovery_max": NV}]
    pts = report.plane_points(rows)
    b = {p["dataset"]: p for p in pts["omnibus"]}["bimove"]
    check("5a - omnibus plane, bimove: x=omnibus 0.10, y=1-0.15=0.85, bar 0.79-0.93 (1-max .. 1-min), filled (p<0.05)",
          (b["x"], round(b["y"], 12), round(b["y_lo"], 12), round(b["y_hi"], 12), b["filled"]) == (0.10, 0.85, 0.79, 0.93, True),
          f"point={b}")
    w = {p["dataset"]: p for p in pts["worst_pair"]}
    check("5b - worst-pair plane: x=worst pair R2_adj; filled only if the Holm p of the worst pair < 0.05",
          w["bimove"]["x"] == 0.05 and w["bimove"]["filled"] is False and w["usc_had"]["filled"] is True)
    m = {p["dataset"]: p for p in pts["median_pair"]}
    bp = {p["dataset"]: p for p in pts["best_pair"]}
    check("5d - median plane: x=median pair R2_adj, always filled; best plane: x=best R2_adj, filled if Holm p < 0.05",
          m["usc_had"]["x"] == 0.30 and m["bimove"]["filled"] is True and bp["usc_had"]["x"] == 0.80
          and bp["usc_had"]["filled"] is False and bp["bimove"]["filled"] is True)
    check("5c - dataset without a discovery value (pamap2) is excluded from every plane and listed in 'excluded'",
          all([p["dataset"] for p in pts[k]] == ["bimove", "usc_had"] for k in report.PLANES) and pts["excluded"] == ["pamap2"])


def test_best_pair():
    pairs = pd.DataFrame([{"a": "x", "b": "y", "testable": True, "R2_adj": 0.05, "p_holm": 0.2},
                          {"a": "x", "b": "z", "testable": True, "R2_adj": 0.30, "p_holm": 0.01},
                          {"a": "y", "b": "z", "testable": False, "R2_adj": 0.99, "p_holm": None}])
    bp = report.best_pair(pairs)
    check("5e - best pair = testable pair with the highest R2_adj (untestable pairs ignored)",
          (bp["best_pair"], bp["best_R2_adj"], bp["best_p_holm"]) == ("x - z", 0.30, 0.01), f"bp={bp}")


def test_plane_labels():
    labels = report.plane_labels()
    bad = [k for k, v in labels.items() if "\\n" in v]
    check("6b - axis labels use real line breaks, no literal backslash-n", not bad, f"bad={bad}")


def test_render():
    import tempfile
    from pathlib import Path

    pairs = [{"a": "x", "b": "y", "testable": True, "R2_adj": 0.05, "p_holm": 0.20, "ambiguous": True, "p_reachable": True},
             {"a": "x", "b": "z", "testable": True, "R2_adj": 0.30, "p_holm": 0.01, "ambiguous": False, "p_reachable": True},
             {"a": "y", "b": "z", "testable": False, "R2_adj": None, "p_holm": None, "ambiguous": None, "p_reachable": None}]
    rows = [{"dataset": "bimove", "n_runs": 498, "R2_adj_omnibus": 0.10, "p_omnibus": 0.001, "worst_R2_adj": 0.05,
             "worst_p_holm": 0.2, "median_pair_R2_adj": 0.07, "best_R2_adj": 0.12, "best_p_holm": 0.001,
             "discovery_median": 0.15, "discovery_min": 0.07, "discovery_max": 0.21},
            {"dataset": "usc_had", "n_runs": 840, "R2_adj_omnibus": 0.40, "p_omnibus": 0.001, "worst_R2_adj": 0.06,
             "worst_p_holm": 0.001, "median_pair_R2_adj": 0.30, "best_R2_adj": 0.80, "best_p_holm": 0.2,
             "discovery_median": 0.09, "discovery_min": 0.06, "discovery_max": 0.15}]
    with tempfile.TemporaryDirectory() as tmp:
        h, p = Path(tmp) / "h.png", Path(tmp) / "p.png"
        report.render_heatmap(report.pair_matrix(pairs), str(h), title="demo")
        report.render_plane(report.plane_points(rows), rows, "best_pair", str(p))
        sizes = (h.stat().st_size if h.exists() else 0, p.stat().st_size if p.exists() else 0)
    check("6a - heatmap and plane PNG files are produced and not empty", min(sizes) > 1000, f"sizes={sizes}")


def _synthetic_dataset(root):
    from pathlib import Path

    rng = np.random.default_rng(12)
    rows, long_rows = [], []
    for u in range(4):
        for a, act in enumerate(("walk", "sit", "run")):
            for r in range(5):
                ex = a * 5 + r  # execution number, unique per user: 0..14
                vals = rng.normal(a * 1.5 + u * 0.3, 1.0, size=3)
                rows.append({"user": f"u{u}", "execution": ex, "activity": act, **{f"f{i}": v for i, v in enumerate(vals)}})
                long_rows.append({"user": f"u{u}", "execution": ex, "activity": act, "duration_s": ex + 1.0})
    d = Path(root) / "toy"
    d.mkdir()
    pd.DataFrame(rows).to_csv(d / "scalar_metrics_wide.csv", index=False)
    pd.DataFrame(long_rows).to_csv(d / "scalar_metrics.csv", index=False)
    return d


def test_run_dataset():
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        d = _synthetic_dataset(tmp)
        row = report.run_dataset(str(d), n_perm=99, n_orders=10)
        files = sorted(p.name for p in (d / "reports").iterdir())
        params = pd.read_csv(d / "reports" / "params.csv").set_index("parameter")["value"]
        row_f = report.run_dataset(str(d), n_perm=99, n_orders=10, min_duration_s=8.0)
    check("7a - reports/ gets the agreed short file names",
          files == ["classes.csv", "coverage.csv", "inter_subject.csv", "intra_discovery.csv",
                    "pairs.csv", "pairs_heatmap.png", "params.csv", "summary.csv"], f"files={files}")
    check("7b - summary row: 60 runs, 4 subjects, 3 activities, 3 features, dataset name from the folder",
          (row["dataset"], row["n_runs"], row["n_subjects"], row["n_activities"], row["p_features"]) == ("toy", 60, 4, 3, 3),
          f"row={[row['dataset'], row['n_runs'], row['n_subjects'], row['n_activities'], row['p_features']]}")
    check("7c - params.csv records the values used (n_perm=99, n_orders=10)",
          str(params["n_perm"]) == "99" and str(params["n_orders"]) == "10")
    # executions numbered 0..14 per user with duration = execution+1: duration >= 8 keeps executions 7..14 = 8 per user
    check("7d - min_duration_s=8 drops the shorter executions: 4 users x 8 = 32 runs", row_f["n_runs"] == 32,
          f"n_runs={row_f['n_runs']}")


def test_build_final():
    import shutil
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        d1 = _synthetic_dataset(tmp)
        d2 = Path(tmp) / "toy2"
        shutil.copytree(d1, d2)
        for d in (d1, d2):
            report.run_dataset(str(d), n_perm=99, n_orders=10)
        final = Path(tmp) / "final"
        rows = report.build_final([str(d1), str(d2)], str(final))
        files = sorted(p.name for p in final.iterdir())
        shared = sorted(p.name for p in (final / "shared_axes").iterdir())
        summ = pd.read_csv(final / "summary.csv")
    check("8a - final/ holds summary.csv, params.csv and one plane_<kind>.png per plane",
          files == ["params.csv", "plane_best_pair.png", "plane_median_pair.png", "plane_omnibus.png",
                    "plane_worst_pair.png", "shared_axes", "summary.csv"], f"files={files}")
    check("8d - final/shared_axes holds the four planes on common axes plus the combined image",
          shared == ["plane_best_pair.png", "plane_combined.png", "plane_median_pair.png", "plane_omnibus.png",
                     "plane_worst_pair.png"], f"shared={shared}")
    check("8c - final summary gains the best pair columns", {"best_pair", "best_R2_adj", "best_p_holm"} <= set(summ.columns))
    check("8b - final summary has one row per dataset, in the order given",
          list(summ["dataset"]) == ["toy", "toy2"] and len(rows) == 2, f"datasets={list(summ['dataset'])}")


def main():
    test_summary_row()
    test_class_detail()
    test_parameters_table()
    test_pair_matrix()
    test_plane_points()
    test_best_pair()
    test_render()
    test_plane_labels()
    test_run_dataset()
    test_build_final()
    ok = all(RESULTS)
    print("ALL TESTS OK" if ok else "AT LEAST ONE TEST FAILED")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
