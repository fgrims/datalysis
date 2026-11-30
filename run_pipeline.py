#!/usr/bin/env python3
"""End-to-end driver of the variability analysis (cross-platform, no HPC needed).

For every selected dataset it runs, in order:

  download  fetch and extract the public archive into data/<name>/  (datasets/download.py)
  extract   raw files -> long CSV of scalar metrics                 (datasets/<name>/extract.py)
  pivot     long -> wide, one row per execution                     (analysis/detect_replication.py)
  analyze   all execution-level analyses -> results/<name>/reports/ (analysis/report.py run,
            omnibus.py, subject_omnibus.py, discovery_tau.py)

and then, once over all datasets that have been analysed:

  final     cross-dataset tables and figures -> results/final/      (analysis/report.py final,
            inter_subject_plot.py)

Optional step (not in the default list):

  extras    a Markdown PERMANOVA/PERMDISP report and accumulation-curve plots
            -> results/<name>/extras/  (analysis/permanova.py, accumulation_curve.py)

Examples:
    python run_pipeline.py                         # everything, every dataset found
    python run_pipeline.py uci_har usc_had         # only two datasets
    python run_pipeline.py --steps analyze final   # re-run the analysis on existing CSVs
    python run_pipeline.py --quick                 # fewer permutations: fast smoke run
    python run_pipeline.py --jobs 3                # three datasets in parallel
    python run_pipeline.py --test                  # run the self-tests only
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parent
ANALYSIS = REPO / "analysis"
PY = sys.executable

ALL_DATASETS = ("bimove", "pamap2", "uci_har", "wisdm", "usc_had", "opportunity")
DOWNLOADABLE = ("pamap2", "uci_har", "wisdm", "usc_had", "opportunity")
# folder handed to extract.py, relative to <data-dir>/<name>/
RAW_SUBDIR = {
    "bimove": ".",
    "pamap2": ".",
    "uci_har": "UCI HAR Dataset",
    "wisdm": "wisdm-dataset/raw",
    "usc_had": ".",
    "opportunity": "OpportunityUCIDataset/dataset",
}
DEFAULT_STEPS = ("download", "extract", "pivot", "analyze", "final")
PER_DATASET_STEPS = ("download", "extract", "pivot", "analyze", "extras")
ID_COLS = ("user", "execution", "activity")
VALUE_COLS = ("mean", "std", "peak", "rms", "energy")


class StepFailed(RuntimeError):
    pass


def run(cmd: list, log, cwd: Path = REPO, allow_fail: bool = False) -> int:
    """Run a command, streaming its output to `log` (a text file object or sys.stdout)."""
    log.write("$ " + " ".join(str(c) for c in cmd) + "\n")
    log.flush()
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", "MPLBACKEND": "Agg"}
    proc = subprocess.Popen([str(c) for c in cmd], cwd=cwd, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                            bufsize=1, env=env)
    for line in proc.stdout:
        log.write(line)
    log.flush()
    rc = proc.wait()
    if rc != 0 and not allow_fail:
        raise StepFailed(f"command failed with exit code {rc}: {' '.join(str(c) for c in cmd)}")
    return rc


def feature_columns(wide_csv: Path) -> list:
    with open(wide_csv, newline="") as f:
        header = next(csv.reader(f))
    return [c for c in header if c not in ID_COLS]


def activities_with_min_runs(wide_csv: Path, k: int = 2) -> list:
    counts: dict = {}
    with open(wide_csv, newline="") as f:
        for row in csv.DictReader(f):
            counts[row["activity"]] = counts.get(row["activity"], 0) + 1
    return sorted(a for a, n in counts.items() if n >= k)


def dataset_chain(name: str, steps: list, a: argparse.Namespace, log) -> str:
    """All per-dataset steps for one dataset. Returns a one-line status."""
    raw_root = a.data_dir / name
    out = a.results_dir / name
    long_csv, wide_csv = out / "scalar_metrics.csv", out / "scalar_metrics_wide.csv"
    t0 = time.time()

    if "download" in steps:
        log.write(f"\n=== [{name}] download\n")
        if name in DOWNLOADABLE:
            run([PY, REPO / "datasets" / "download.py", name, "--data-dir", a.data_dir], log)
        elif not raw_root.is_dir():
            return (f"{name}: SKIPPED - not downloadable and {raw_root} does not exist "
                    f"(copy the dataset there by hand, see README.md)")
        else:
            log.write(f"[info] {name} is not downloadable; using the copy in {raw_root}\n")

    if "extract" in steps:
        log.write(f"\n=== [{name}] extract\n")
        src = raw_root / RAW_SUBDIR[name]
        if not src.is_dir():
            return f"{name}: SKIPPED - raw data not found at {src}"
        run([PY, REPO / "datasets" / name / "extract.py", "--dataset", src, "--out", long_csv], log)

    if "pivot" in steps:
        log.write(f"\n=== [{name}] pivot long -> wide\n")
        if not long_csv.is_file():
            return f"{name}: SKIPPED - {long_csv} missing (run the extract step first)"
        run([PY, ANALYSIS / "detect_replication.py", long_csv,
             "--id-cols", "user", "execution", "--group-col", "activity", "--pivot-col", "column",
             "--value-cols", *VALUE_COLS, "--output", wide_csv], log)

    if "analyze" in steps:
        if not wide_csv.is_file():
            return f"{name}: SKIPPED - {wide_csv} missing (run the pivot step first)"
        perm, orders, seed = ["--n-perm", a.n_perm], ["--n-orders", a.n_orders], ["--seed", a.seed]
        log.write(f"\n=== [{name}] analyze: pairwise PERMANOVA, discovery, subject level\n")
        run([PY, ANALYSIS / "report.py", "run", out, *perm, *orders, *seed], log)
        log.write(f"\n=== [{name}] analyze: omnibus PERMANOVA + PERMDISP\n")
        run([PY, ANALYSIS / "omnibus.py", out, *perm, *seed], log)
        log.write(f"\n=== [{name}] analyze: inter-subject PERMANOVA + PERMDISP, intra-subject coverage\n")
        run([PY, ANALYSIS / "subject_omnibus.py", out, *perm, *seed], log)
        log.write(f"\n=== [{name}] analyze: discovery rate at tau = 10/15/25th percentile\n")
        run([PY, ANALYSIS / "discovery_tau.py", out, *orders, *seed], log)

    if "extras" in steps:
        if not wide_csv.is_file():
            return f"{name}: SKIPPED extras - {wide_csv} missing"
        extras = out / "extras"
        feats = feature_columns(wide_csv)
        log.write(f"\n=== [{name}] extras: PERMANOVA/PERMDISP Markdown report\n")
        run([PY, ANALYSIS / "permanova.py", wide_csv, "--group-col", "activity", "--feature-cols", *feats,
             "--n-perm", "999", "--output-dir", extras], log)
        groups = activities_with_min_runs(wide_csv, 2)  # the curve needs at least 2 executions
        log.write(f"\n=== [{name}] extras: accumulation curves ({len(groups)} activities with n >= 2)\n")
        run([PY, ANALYSIS / "accumulation_curve.py", wide_csv, "--group-col", "activity",
             "--feature-cols", *feats, "--groups", *groups, "--percentiles", "10", "15", "25",
             "--output-dir", extras / "accumulation_curves"], log)

    return f"{name}: OK ({time.time() - t0:.0f} s)"


def final_step(a: argparse.Namespace, names: list, log) -> str:
    done = [n for n in names if (a.results_dir / n / "reports" / "summary.csv").is_file()
            and (a.results_dir / n / "reports" / "omnibus.csv").is_file()]
    if not done:
        return "final: SKIPPED - no analysed dataset found"
    log.write(f"\n=== final: cross-dataset outputs for {', '.join(done)}\n")
    # run inside results/ with bare names so that dataset labels in tables and plots are clean
    run([PY, ANALYSIS / "report.py", "final", *done, "--out-dir", "final"], log, cwd=a.results_dir)
    run([PY, ANALYSIS / "inter_subject_plot.py", *done, "--out-dir", "final"], log, cwd=a.results_dir)
    return f"final: OK -> {a.results_dir / 'final'} ({len(done)} datasets)"


def run_tests() -> int:
    tests = sorted((REPO / "tests").glob("verify_*.py"))
    failed = []
    for t in tests:
        print(f"\n=== {t.name}")
        if run([PY, t], sys.stdout, allow_fail=True) != 0:
            failed.append(t.name)
    print("\n" + ("ALL SELF-TESTS PASSED" if not failed else f"FAILED: {', '.join(failed)}"))
    return 1 if failed else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="*", help=f"datasets to process (default: all of {', '.join(ALL_DATASETS)})")
    ap.add_argument("--steps", nargs="+", default=list(DEFAULT_STEPS),
                    choices=list(DEFAULT_STEPS) + ["extras"], help="steps to run (default: %(default)s)")
    ap.add_argument("--data-dir", type=Path, default=REPO / "data", help="raw datasets root (default: data/)")
    ap.add_argument("--results-dir", type=Path, default=REPO / "results", help="outputs root (default: results/)")
    ap.add_argument("--n-perm", type=int, default=9999, help="permutations for PERMANOVA/PERMDISP (default: 9999)")
    ap.add_argument("--n-orders", type=int, default=1000, help="random orderings for the discovery rate (default: 1000)")
    ap.add_argument("--seed", type=int, default=42, help="random seed (default: 42)")
    ap.add_argument("--quick", action="store_true", help="smoke run: --n-perm 199 --n-orders 100")
    ap.add_argument("--jobs", type=int, default=1, help="datasets processed in parallel (default: 1)")
    ap.add_argument("--test", action="store_true", help="run the self-tests in tests/ and exit")
    a = ap.parse_args()

    if a.test:
        return run_tests()
    if a.quick:
        a.n_perm, a.n_orders = 199, 100
    unknown = [d for d in a.datasets if d not in ALL_DATASETS]
    if unknown:
        ap.error(f"unknown dataset(s) {unknown}; choose from {list(ALL_DATASETS)}")
    names = a.datasets or list(ALL_DATASETS)
    a.data_dir, a.results_dir = a.data_dir.resolve(), a.results_dir.resolve()
    a.results_dir.mkdir(parents=True, exist_ok=True)
    per_ds = [s for s in a.steps if s in PER_DATASET_STEPS]

    statuses = []
    if per_ds:
        def job(name: str) -> str:
            if a.jobs == 1:
                log = sys.stdout
                try:
                    return dataset_chain(name, per_ds, a, log)
                except StepFailed as e:
                    return f"{name}: FAILED - {e}"
            log_path = a.results_dir / "logs" / f"{name}.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(log_path, "w", encoding="utf-8") as log:
                try:
                    status = dataset_chain(name, per_ds, a, log)
                except StepFailed as e:
                    status = f"{name}: FAILED - {e} (log: {log_path})"
            print(status, flush=True)
            return status

        if a.jobs == 1:
            statuses = [job(n) for n in names]
        else:
            print(f"Running {len(names)} datasets with {a.jobs} parallel jobs; logs in {a.results_dir / 'logs'}")
            with ThreadPoolExecutor(max_workers=a.jobs) as ex:
                statuses = list(ex.map(job, names))

    if "final" in a.steps:
        try:
            statuses.append(final_step(a, names, sys.stdout))
        except StepFailed as e:
            statuses.append(f"final: FAILED - {e}")

    print("\n=== Summary")
    for s in statuses:
        print("  " + s)
    return 1 if any("FAILED" in s for s in statuses) else 0


if __name__ == "__main__":
    raise SystemExit(main())
