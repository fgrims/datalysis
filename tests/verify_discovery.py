"""
Self-test for discovery.py (tail discovery rate per class: orderings, tau stability,
class summary), using synthetic data and hand-worked values only. Protocol:
see README.md, section "Methodology".

Run: python3 verify_discovery.py   (prints ALL TESTS OK, exits non-zero on failure)
"""

import sys as _sys
from pathlib import Path as _Path

# The analysis modules live in ../analysis and import each other by flat name.
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "analysis"))


import sys

import numpy as np

import discovery
from accumulation_curve import new_pattern_counts

RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(f"TEST {name} {'OK' if cond else 'FAILED'} {detail}".rstrip())


def test_counts_and_tail_rate():
    # hand case: points 0, 1, 10, 11 with tau=2 -> 0 new; 1 within 2 of 0; 10 new; 11 within 2 of 10
    got = new_pattern_counts(np.array([[0.0], [1.0], [10.0], [11.0]]), tau=2.0).tolist()
    check("1a - leader counts, hand case -> [1,1,2,2]", got == [1, 1, 2, 2], f"got={got}")

    # n=10 -> tail starts after int(0.8*10)=8 runs; patterns go 4 -> 5 over the last 2 runs -> 0.5
    got = discovery.tail_rate(np.array([1, 1, 2, 2, 3, 3, 4, 4, 5, 5]))
    check("1b - tail rate over the last 20%: (5-4)/2 = 0.5", abs(got - 0.5) < 1e-12, f"got={got}")
    got = discovery.tail_rate(np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]))
    check("1c - every run new -> tail rate 1.0", abs(got - 1.0) < 1e-12, f"got={got}")


def test_class_discovery():
    # two clusters of exactly identical runs: only 2 distinct patterns whatever the ordering,
    # and both are seen long before the last 4 runs (each cluster has 10 runs) -> rate 0 everywhere
    X = np.vstack([np.zeros((10, 3)), np.ones((10, 3)) * 5.0])
    res = discovery.class_discovery(X, percentiles=(10, 15, 25), n_orders=50, seed=1)
    ok = all(v["rate"] == 0.0 and v["rate_p10"] == 0.0 and v["rate_p90"] == 0.0 and len(v["rates"]) == 50
             for v in res["by_percentile"].values())
    check("2a - identical-run clusters: tail rate 0 with p10=p90=0, one rate per ordering (n_orders=50)", ok)
    check("2b - reports n=20 and 4 runs in the last 20%", (res["n"], res["n_tail"]) == (20, 4),
          f"n={res['n']} n_tail={res['n_tail']}")

    rng = np.random.default_rng(2)
    Xr = rng.normal(size=(60, 4))
    a = discovery.class_discovery(Xr, percentiles=(15,), n_orders=100, seed=5)["by_percentile"][15]
    b = discovery.class_discovery(Xr, percentiles=(15,), n_orders=100, seed=5)["by_percentile"][15]
    check("2c - same seed gives identical rates; rate lies between p10 and p90 of the orderings",
          np.array_equal(a["rates"], b["rates"]) and a["rate_p10"] <= a["rate"] <= a["rate_p90"] and a["rate_p10"] < a["rate_p90"],
          f"p10={a['rate_p10']:.3f} rate={a['rate']:.3f} p90={a['rate_p90']:.3f}")


def test_rank_stability():
    classes = ["a", "b", "c", "d"]
    same = {10: dict(zip(classes, [0.4, 0.3, 0.2, 0.1])), 15: dict(zip(classes, [0.35, 0.25, 0.15, 0.05])),
            25: dict(zip(classes, [0.3, 0.2, 0.1, 0.02]))}
    st = discovery.rank_stability(same)
    check("3a - same class order at every tau -> Spearman 1.0 for all tau pairs",
          all(abs(v - 1.0) < 1e-12 for v in st.values()) and len(st) == 3, f"st={st}")

    # one adjacent swap among 4 classes: rho = 1 - 6*sum(d^2)/(n(n^2-1)) = 1 - 6*2/(4*15) = 0.8
    swapped = dict(same); swapped[15] = dict(zip(classes, [0.35, 0.25, 0.05, 0.15]))
    st = discovery.rank_stability(swapped)
    check("3b - one adjacent inversion between 4 classes -> Spearman 0.8 (10 vs 15)",
          abs(st[(10, 15)] - 0.8) < 1e-12, f"rho={st[(10, 15)]:.4f}")

    two = {10: {"a": 0.3, "b": 0.1}, 15: {"a": 0.2, "b": 0.05}, 25: {"a": 0.1, "b": 0.02}}
    check("3c - fewer than 3 classes: not evaluable (None), not a trivial +/-1",
          all(v is None for v in discovery.rank_stability(two).values()))


def test_summarize_classes():
    rates = {"a": 0.1, "b": 0.3, "c": 0.9}
    ns = {"a": 25, "b": 40, "c": 10}
    s = discovery.summarize_classes(rates, ns, min_n=20)
    check("4a - summary over classes with n>=20 only: median 0.2, min 0.1, max 0.3, used 2/3",
          (round(s["median"], 12), s["min"], s["max"], s["n_used"], s["n_total"]) == (0.2, 0.1, 0.3, 2, 3),
          f"s={s}")
    check("4b - the class below the threshold is marked indicative and excluded", s["indicative"] == ["c"])

    s = discovery.summarize_classes({"x": 0.4, "y": 0.2}, {"x": 7, "y": 12}, min_n=20)
    check("4c - no class reaches the threshold (PAMAP2-like): no summary, all indicative",
          s["median"] is None and s["n_used"] == 0 and s["indicative"] == ["x", "y"])

    s = discovery.summarize_classes(rates, ns, min_n=5)
    check("4d - min_n is a parameter: at 5 all three classes are used (median 0.3)",
          s["n_used"] == 3 and abs(s["median"] - 0.3) < 1e-12)


def test_run():
    import inspect
    import tempfile
    from pathlib import Path

    import pandas as pd

    rng = np.random.default_rng(4)
    rows = []
    for g, n, scale in (("A", 30, 1.0), ("B", 25, 1.0), ("C", 22, 50.0), ("S", 1, 1.0), ("T", 6, 1.0)):
        for _ in range(n):
            v = rng.normal(size=3); v[0] *= scale
            rows.append({"activity": g, "f0": v[0], "f1": v[1], "f2": v[2]})
    df = pd.DataFrame(rows); feats = ["f0", "f1", "f2"]
    with tempfile.TemporaryDirectory() as tmp:
        csv = Path(tmp) / "w.csv"; df.to_csv(csv, index=False)
        full = discovery.run(str(csv), "activity", feats, n_orders=20, seed=1, output_csv=str(Path(tmp) / "t.csv"))
        sub = discovery.run(str(csv), "activity", feats, groups=["A", "B"], n_orders=20, seed=1,
                            output_csv=str(Path(tmp) / "t2.csv"))
        table = pd.read_csv(Path(tmp) / "t.csv")

    tau = lambda res: res["table"][(res["table"]["group"] == "A") & (res["table"]["percentile"] == 15)]["tau"].iloc[0]
    check("5a - global z-score is computed on the whole dataset BEFORE the --groups filter (same tau for A)",
          abs(tau(full) - tau(sub)) < 1e-12, f"tau full={tau(full):.6f} filtered={tau(sub):.6f}")
    check("5b - CSV: one row per (class, tau) for classes with n>=2; the single-run class has no row",
          len(table) == 4 * 3 and "S" not in set(table["group"]) and
          {"group", "percentile", "tau", "n", "n_tail", "rate", "rate_p10", "rate_p90", "indicative"} <= set(table.columns),
          f"rows={len(table)}")
    ind = table.groupby("group")["indicative"].first().to_dict()
    check("5c - classes below n=20 (here T with 6 runs) are indicative, A, B, C are not",
          ind == {"A": False, "B": False, "C": False, "T": True}, f"ind={ind}")
    check("5d - summary at tau 15 uses only A, B, C (3 of 4) and stability is reported",
          full["summary"]["n_used"] == 3 and full["summary"]["n_total"] == 4 and len(full["stability"]) == 3)
    d = inspect.signature(discovery.run).parameters
    check("5e - defaults: 1000 orderings, min_n 20, percentiles 10/15/25",
          d["n_orders"].default == 1000 and d["min_n"].default == 20 and tuple(d["percentiles"].default) == (10, 15, 25))


def main():
    test_counts_and_tail_rate()
    test_class_discovery()
    test_rank_stability()
    test_summarize_classes()
    test_run()
    ok = all(RESULTS)
    print("ALL TESTS OK" if ok else "AT LEAST ONE TEST FAILED")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
