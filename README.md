# HAR Variability Analysis

Code to measure the **inter-activity** and **intra-activity** variability of human
activity recognition (HAR) datasets with one common, non-parametric methodology.
Every dataset is turned into the same table: one row per *execution* (one complete
instance of an activity performed by a subject), described by simple scalar features of
each sensor signal. Then the same statistical analyses run on every dataset:

- **Inter-activity (inter-class).** How well activities separate in feature space:
  omnibus and pairwise PERMANOVA with adjusted R², Holm-corrected p-values and PERMDISP
  flags.
- **Intra-activity (intra-class).** How much of each activity's range of variation
  the recorded executions cover: discovery rate / coverage from distinct-pattern
  accumulation curves.
- **Inter-subject and intra-subject.** The same questions with the subjects as
  groups inside each activity, wherever the dataset has enough repetitions.

Six datasets are supported out of the box: **BiMoVE**, **PAMAP2**, **UCI HAR**,
**WISDM**, **USC-HAD** and **OPPORTUNITY**. Adding another one only needs a parser (see
[Adding a new dataset](#adding-a-new-dataset)).

The repository holds only code. Raw datasets are downloaded (or copied) into `data/`,
and every output goes to `results/`. Both folders are git-ignored.

---

## Contents

- [Quick start](#quick-start)
- [Requirements](#requirements)
- [Getting the data](#getting-the-data)
- [Running the pipeline](#running-the-pipeline)
- [Repository layout](#repository-layout)
- [What the pipeline does](#what-the-pipeline-does)
- [Methodology](#methodology)
- [Parameters](#parameters)
- [Outputs](#outputs)
- [Datasets](#datasets)
- [Running single scripts](#running-single-scripts)
- [Adding a new dataset](#adding-a-new-dataset)
- [Self-tests](#self-tests)
- [Known limitations](#known-limitations)
- [Troubleshooting](#troubleshooting)
- [References](#references)

---

## Quick start

```bash
git clone <this-repo-url> har-variability-analysis
cd har-variability-analysis

python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python run_pipeline.py --test        # self-tests (a few seconds)
python run_pipeline.py --quick uci_har usc_had   # small smoke run: downloads + analysis
python run_pipeline.py               # full run on every dataset
```

The full run downloads the five public datasets (about 1.5 GB of archives), extracts the
features and runs every analysis. BiMoVE is not public: the pipeline skips it, with a
message, unless you copy it into `data/bimove/` (see [Getting the data](#getting-the-data)).

## Requirements

- Python **3.9 or newer** (tested with 3.11)
- `numpy`, `pandas`, `scipy`, `matplotlib` (see `requirements.txt`)
- About 4 GB of free disk space for the raw data, and 4–8 GB of RAM. The largest
  distance matrix (OPPORTUNITY, about 3,600 executions) needs a few hundred MB.

Nothing else is needed: no GPU, no compiler, no cluster, no R. The code runs on Linux,
macOS and Windows.

## Getting the data

### Public datasets (automatic)

```bash
python datasets/download.py                 # all five public datasets
python datasets/download.py pamap2 wisdm    # only some of them
python datasets/download.py --list          # names, source URLs, target folders
```

Each dataset is extracted into `data/<name>/`, and the archive is kept in
`data/_downloads/` (`--delete-zip` removes it). The script is idempotent: it skips
anything already downloaded or extracted. `run_pipeline.py` calls it automatically
during the `download` step.

| Name          | Source                                                                                                      | Extracted layout                                           |
|---------------|-------------------------------------------------------------------------------------------------------------|------------------------------------------------------------|
| `pamap2`      | [UCI #231](https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring)                     | `data/pamap2/**/Protocol/subject1xx.dat` (+ `Optional/`)   |
| `uci_har`     | [UCI #240](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)            | `data/uci_har/UCI HAR Dataset/{train,test}/`               |
| `wisdm`       | [UCI #507](https://archive.ics.uci.edu/dataset/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset) | `data/wisdm/wisdm-dataset/raw/{phone,watch}/{accel,gyro}/` |
| `usc_had`     | [sipi.usc.edu/had](https://sipi.usc.edu/had/)                                                               | `data/usc_had/Subject{1..14}/a<M>t<T>.mat`                 |
| `opportunity` | [UCI #226](https://archive.ics.uci.edu/dataset/226/opportunity+activity+recognition)                        | `data/opportunity/OpportunityUCIDataset/dataset/*.dat`     |

Only the files the analysis needs are extracted. For example, WISDM's precomputed ARFF
features and OPPORTUNITY's documentation and MATLAB scripts are skipped.

### BiMoVE (manual)

BiMoVE (VR head and controller tracking) cannot be downloaded automatically. Copy it so
that each user has their own folder:

```
data/bimove/<user>/<user>_log_<...>.csv
```

Each CSV has the header `Index,Timestamp,Activity,LogNumber,` followed by 18 tracking
columns (`Head|Right|Left` × `Pos|Rot` × `X|Y|Z`).

### Data stored elsewhere

`--data-dir` points every step at another root. The layout below that root must stay
the same (`<data-dir>/<name>/...`):

```bash
python run_pipeline.py --data-dir /mnt/datasets
```

## Running the pipeline

`run_pipeline.py` is the single entry point. It runs each step as a separate Python
process, so it behaves the same on every operating system.

```bash
python run_pipeline.py [DATASET ...] [--steps STEP ...] [options]
```

| Option                  | Default                                    | Meaning                                                    |
|-------------------------|--------------------------------------------|------------------------------------------------------------|
| `DATASET ...`           | all six                                    | any of `bimove pamap2 uci_har wisdm usc_had opportunity`   |
| `--steps`               | `download extract pivot analyze final`     | steps to run; `extras` is optional (see below)             |
| `--n-perm`              | `9999`                                     | permutations for every PERMANOVA / PERMDISP                |
| `--n-orders`            | `1000`                                     | random orderings for the accumulation curves               |
| `--seed`                | `42`                                       | random seed (results are reproducible with the same seed)  |
| `--quick`               | off                                        | smoke run: `--n-perm 199 --n-orders 100`                   |
| `--jobs N`              | `1`                                        | datasets processed in parallel; logs go to `results/logs/` |
| `--data-dir`            | `data/`                                    | root of the raw datasets                                   |
| `--results-dir`         | `results/`                                 | root of all outputs                                        |
| `--test`                | –                                          | run the self-tests and exit                                |

Typical uses:

```bash
python run_pipeline.py                                  # everything
python run_pipeline.py --jobs 3                         # faster on a multi-core machine
python run_pipeline.py uci_har --steps analyze final    # re-analyse existing CSVs
python run_pipeline.py --steps final                    # only rebuild cross-dataset figures
python run_pipeline.py wisdm --steps extras             # Markdown report, curves
```

A dataset with missing raw data is skipped with a clear message, and the run continues
with the others. The final summary lists the status of each dataset and the exit code
is non-zero if any step failed.

**Running time.** With the default parameters, a full sequential run takes about half an
hour. OPPORTUNITY alone takes about 20 minutes (about 3,600 executions × 225 features).
Each of the other datasets takes one to five minutes. Peak memory stays below 1 GB.
`--jobs` processes several datasets in parallel, but the total time cannot drop below the
OPPORTUNITY time. `--quick` brings the analysis down to
about a minute and is meant only to check that everything works. Report only results
obtained with the defaults.

## Repository layout

```
har-variability-analysis/
├── run_pipeline.py            # end-to-end driver (download → extract → pivot → analyze → final)
├── requirements.txt
├── datasets/
│   ├── download.py            # downloads + extracts the public datasets into data/<name>/
│   ├── bimove/extract.py      # one parser per dataset: raw files → long CSV of scalar metrics
│   ├── pamap2/extract.py
│   ├── uci_har/extract.py
│   ├── wisdm/extract.py
│   ├── usc_had/extract.py
│   └── opportunity/extract.py
├── analysis/                  # statistics (dataset-agnostic, work on any wide CSV)
│   ├── detect_replication.py  # pseudo-replication check + long → wide pivot
│   ├── permanova.py           # PERMANOVA + PERMDISP core (+ standalone Markdown report)
│   ├── pairwise.py            # pairwise PERMANOVA/PERMDISP, Holm, adjusted R², flags
│   ├── accumulation_curve.py  # distinct-pattern accumulation curve (+ standalone plots)
│   ├── discovery.py           # tail discovery rate per class, tau stability
│   ├── subject.py             # inter-/intra-subject analyses, coverage table
│   ├── report.py              # per-dataset run (`run`) and cross-dataset outputs (`final`)
│   ├── omnibus.py             # omnibus PERMANOVA + PERMDISP per dataset
│   ├── subject_omnibus.py     # inter-subject PERMANOVA + PERMDISP, intra-subject coverage
│   ├── discovery_tau.py       # discovery rate / coverage at the three tau percentiles
│   └── inter_subject_plot.py  # cross-dataset inter-subject figures
├── tests/                     # self-tests on synthetic data (verify_*.py)
├── tools/
│   └── summarize_dataset.py   # descriptive summary of an extracted dataset
├── docs/
│   └── interpretation-guide.md  # caveats for reading PERMANOVA / PERMDISP results
├── data/                      # (git-ignored) raw datasets
└── results/                   # (git-ignored) everything the pipeline writes
```

The modules in `analysis/` import each other by plain module name (`from permanova
import permanova`). Run them as scripts (`python analysis/<script>.py ...`), as the
driver does: Python then puts `analysis/` on the import path automatically.

## What the pipeline does

```
data/<name>/ (raw files)
   │  download     datasets/download.py
   │  extract      datasets/<name>/extract.py
   ▼
results/<name>/scalar_metrics.csv        long: one row per execution × signal column
   │  pivot        analysis/detect_replication.py
   ▼
results/<name>/scalar_metrics_wide.csv   wide: one row per execution, p feature columns
   │  analyze      report.py run, omnibus.py, subject_omnibus.py, discovery_tau.py
   ▼
results/<name>/reports/*.csv, *.png
   │  final        report.py final, inter_subject_plot.py
   ▼
results/final/   cross-dataset table and figures
```

### 1. Extraction: a common long format

Each `datasets/<name>/extract.py` knows the raw format of one dataset. It cuts the
recording into **executions** and computes five scalar features for every signal
column (sensor × signal × axis) of every execution:

| Feature  | Definition (NaN samples ignored)  |
|----------|-----------------------------------|
| `mean`   | arithmetic mean                   |
| `std`    | sample standard deviation (ddof = 1) |
| `peak`   | max of absolute value             |
| `rms`    | root mean square                  |
| `energy` | sum of squares                    |

The output schema is the same for every dataset:

```
user, source_file, activity, execution, sensor, signal, axis, column,
n_raw_rows, n_samples, n_valid, n_nan, duration_s, mean, std, peak, rms, energy
```

### 2. Pivot: one row per execution

The long CSV has one row per execution **and signal column**. Treating those rows as
independent observations is pseudo-replication: it inflates N and mixes inter-sensor
differences into the "intra-activity" variance. `detect_replication.py` checks that
every `(user, execution, activity)` unit has a constant number of rows. It then pivots
to the wide format: one row per execution, with `p = 5 × (number of signal columns)`
features named `<column>_<feature>`. All analyses use this wide table only.

### 3. Analysis (per dataset)

Before any distance is computed, rows with missing features are dropped and every
feature is **z-scored once, globally, over the whole dataset**. Distances are Euclidean.
Subsets (a pair of activities, one activity, one subject) are selected from the
standardized matrix without re-standardizing, so values stay comparable within a
dataset. See [Methodology](#methodology) for the details of each measure.

### 4. Final (across datasets)

The per-dataset summaries are gathered into one table. The figures place each dataset
on a plane with *inter-activity separation* (adjusted R²) on the x axis and
*coverage* (1 − discovery rate) on the y axis. A second set of figures shows the
inter-subject variability.

## Methodology

All thresholds below are command-line parameters (see [Parameters](#parameters)).

### Inter-activity (groups = activities)

- **Omnibus PERMANOVA** (Anderson 2001) over all activities: pseudo-F, p-value by
  permutation, R² and the **adjusted R²**

  &nbsp;&nbsp;&nbsp;&nbsp;R²_adj = (R² − E[R²]) / (1 − E[R²]),  with E[R²] = (g − 1) / (n − 1)

  (equivalent to the Ezekiel adjustment used by `vegan::RsquareAdj`). It can be
  negative. The omnibus PERMDISP (Anderson 2006) tests whether the activities differ in
  dispersion.
- **Pairwise PERMANOVA** for every pair of activities. The omnibus test rejects H₀ if
  *at least one* pair differs, so it cannot tell whether *every* activity is separable.
  Pairwise p-values are Holm-corrected within one family per dataset. The pairwise
  R²_adj uses g = 2 and n = n_A + n_B.
  - *Testable pair*: both activities have at least `min_n_pair` (3) executions. The
    other pairs are listed as not testable.
  - *"p not reachable"*: a pair has so few distinct label assignments that its smallest
    exact p-value (1/C(n, n_A), or 2/C(n, n_A) for equal groups) cannot pass Holm at
    α = 0.05. The pair still counts for the worst pair.
  - *"Ambiguous"*: the pairwise PERMDISP (Holm-corrected, separate family) finds
    different dispersions. The separation may then reflect spread as well as location.
    The pair is flagged, not excluded.
  - **Worst pair**: the testable pair with the lowest R²_adj, i.e. the two least
    distinguishable activities. It is reported with the median and best pair, the number
    of pairs not separable after Holm, and the number of ambiguous pairs.

### Intra-activity (one activity at a time)

- **Distinct-pattern accumulation curve.** The executions of the activity are added in
  random order. An execution counts as a *new pattern* if its distance to every
  pattern found so far exceeds a threshold τ. τ is the 15th percentile of the
  activity's own pairwise distances. The 10th and 25th percentiles give a sensitivity
  interval.
- **Discovery rate**: new patterns per execution added over the **last 20 %** of the
  curve, averaged over `n_orders` (1,000) random orderings. The 10th–90th percentile of
  the per-ordering rate is reported as uncertainty. **Coverage = 1 − discovery rate.**
  This value measures how much of the activity's possible variation has been sampled.
  It does not measure how wide that variation is. It depends on the number of executions
  on purpose, so n is always reported next to it.
- **Stability across τ**: Spearman rank correlation of the activity ranking obtained at
  τ = 10th, 15th and 25th percentile (the order between activities matters, not the
  absolute value).
- Only activities with at least `min_n_class` (20) executions enter the dataset summary
  (median, min–max over activities). Activities with fewer executions still get a value
  in the per-class table, flagged as **indicative**.

### Inter-subject (inside each activity, groups = subjects)

PERMANOVA (and PERMDISP) with the subjects as groups. Only subjects with at least
`min_runs_inter` (3) executions of that activity enter. The activity is evaluable only
if at least `min_subjects` (3) such subjects exist. Datasets where each subject performs
each activity only once (e.g. WISDM) are therefore *not evaluable* here. This is a
property of the dataset, not a missing value.

### Intra-subject (activity × subject cells)

- Accumulation curve and discovery rate for cells with at least `min_n_disc_intra` (20)
  executions.
- A **coverage table** lists, for each activity, how many subjects reach the
  inter-subject and intra-subject thresholds. It shows which cells could be evaluated.

### Uncertainty

Uncertainty comes from permutation p-values and from the spread over random orderings
of the accumulation curve. There is no bootstrap over subjects: with 4–9 subjects in
some datasets it would not be meaningful.

## Parameters

| Parameter          | Default    | Description                                                         |
|--------------------|------------|---------------------------------------------------------------------|
| `n_perm`           | 9999       | permutations for PERMANOVA / PERMDISP                               |
| `seed`             | 42         | random seed                                                         |
| `min_n_pair`       | 3          | minimum executions per activity for a pair to be testable           |
| `alpha`            | 0.05       | level for Holm correction and flags                                 |
| `n_orders`         | 1000       | random orderings for the accumulation curve                         |
| `tau_percentiles`  | 10/15/25   | distance percentiles used for τ (15 is the reference)               |
| `min_n_class`      | 20         | minimum executions for an activity to enter the discovery summary  |
| `min_runs_inter`   | 3          | minimum executions per subject (inter-subject analysis)             |
| `min_subjects`     | 3          | minimum evaluable subjects per activity                             |
| `min_n_disc_intra` | 20         | minimum executions per cell (intra-subject discovery rate)          |
| `min_duration_s`   | none       | optional filter: drop executions shorter than this                  |

`run_pipeline.py` exposes `--n-perm`, `--n-orders` and `--seed`. To change any other
threshold, run `analysis/report.py run` directly. It accepts `--min-n-pair`,
`--min-n-class`, `--min-runs-inter`, `--min-subjects`,
`--min-n-disc-intra` and `--min-duration-s`. The values actually used are written to
`reports/params.csv` for every run.

## Outputs

### Per dataset: `results/<name>/`

| File                                   | Content                                                                                   |
|----------------------------------------|-------------------------------------------------------------------------------------------|
| `scalar_metrics.csv`                   | long table written by the extractor                                                      |
| `scalar_metrics_wide.csv`              | one row per execution (`user, execution, activity` + p features)                         |
| `reports/summary.csv`                  | one-row summary of the dataset (columns below)                                           |
| `reports/omnibus.csv`                  | omnibus PERMANOVA (F, R², R²_adj, p) and PERMDISP (F, p)                                 |
| `reports/omnibus_dispersion.csv`       | mean distance to centroid and trace(S) per activity                                      |
| `reports/pairs.csv`                    | every pair: n, testable, R²_adj, p, Holm p, PERMDISP p, flags                             |
| `reports/pairs_heatmap.png`            | heatmap of pairwise R²_adj with flags (N = not separable, A = ambiguous, U = p not reachable, x = not testable) |
| `reports/classes.csv`                  | per activity: n, discovery rate at τ15 with τ10–τ25 interval, indicative flag                    |
| `reports/discovery_by_tau.csv`         | per activity and τ percentile: discovery rate, p10/p90 over orderings, **coverage**      |
| `reports/inter_subject.csv`            | inter-subject PERMANOVA per activity                                                     |
| `reports/inter_subject_full.csv`       | same, with inter-subject PERMDISP                                                        |
| `reports/intra_discovery.csv`          | discovery rate of every cell with ≥ 20 executions                                        |
| `reports/intra_coverage.csv`           | per activity: intra-subject coverage (median, min, max over subjects) and subjects used  |
| `reports/coverage.csv`                 | per activity: executions, subjects, subjects reaching the 3 / 20 execution thresholds     |
| `reports/params.csv`                   | parameter values used                                                                    |
| `extras/` (optional)                   | PERMANOVA Markdown report, accumulation-curve plots                                      |

### Across datasets: `results/final/`

| File                                         | Content                                                                 |
|----------------------------------------------|-------------------------------------------------------------------------|
| `summary.csv`                                | one row per dataset (columns below)                                     |
| `params.csv`                                 | parameter values used                                                   |
| `plane_omnibus.png`                          | coverage vs omnibus R²_adj, one marker per dataset                      |
| `plane_worst_pair.png`, `plane_median_pair.png`, `plane_best_pair.png` | coverage vs worst / median / best pair R²_adj |
| `shared_axes/`                               | the same four planes on one common x range, plus `plane_combined.png`   |
| `inter_subject.png/.pdf`                     | inter-subject R²_adj per activity and vs the omnibus R²_adj             |
| `inter_subject_strip*.png/.pdf`, `inter_subject_cleveland.png/.pdf` | alternative views of the same data             |
| `inter_subject_joint.csv`                    | table behind the inter-subject figures                                  |

On the planes, the marker is filled when the corresponding p-value is below 0.05 (omnibus
p, or Holm p of the worst / best pair). The vertical bar spans the min–max coverage over
activities. A dataset with no activity of at least 20 executions has no coverage value
and is left out of the planes (it is still in the table).

### Columns of `summary.csv`

| Column                         | Meaning                                                                      |
|--------------------------------|------------------------------------------------------------------------------|
| `n_runs`, `n_subjects`, `n_activities`, `p_features` | executions analysed, subjects, activities, features            |
| `R2_adj_omnibus`, `p_omnibus`  | omnibus PERMANOVA                                                            |
| `worst_pair`, `worst_R2_adj`, `worst_p_holm` | least separable pair                                           |
| `median_pair_R2_adj`           | median pairwise R²_adj                                                       |
| `best_pair`, `best_R2_adj`, `best_p_holm`    | most separable pair                                            |
| `not_separable`, `ambiguous`   | pairs not separable after Holm / ambiguous pairs, out of testable pairs      |
| `discovery_median`, `discovery_min`, `discovery_max` | discovery rate over activities with n ≥ 20 (coverage = 1 − value) |
| `discovery_classes`            | activities that entered the discovery summary / total activities            |
| `spearman_min`                 | lowest rank correlation between the τ10, τ15 and τ25 activity rankings       |

A value of `not evaluable` means the dataset does not meet the protocol for that measure
(e.g. no activity with n ≥ 20). It is a result, not an error.

## Datasets

What each parser treats as one execution, and the resulting dimensions. The executions
column gives the number analysed after the pivot and the removal of executions with
missing features. Use these numbers to check a fresh run.

| Dataset       | Sensors used                                                    | Execution unit                                   | Subjects | Activities | Executions | p   |
|---------------|-----------------------------------------------------------------|--------------------------------------------------|---------:|-----------:|-----------:|----:|
| BiMoVE        | VR head + 2 controllers, position + rotation, 3 axes            | contiguous `(Activity, LogNumber)` block        | 38       | 4          | 498        | 90  |
| PAMAP2        | 3 IMUs (hand, chest, ankle): acc16, acc6, gyro, mag, temperature + heart rate | contiguous block of the same activity label | 9 | 18 | 125 | 200 |
| UCI HAR       | waist smartphone: body acc, body gyro, total acc                | contiguous block of windows, signal rebuilt from the 50 %-overlap windows | 30 | 6 | 400 | 45 |
| WISDM         | phone + watch, accelerometer + gyroscope                        | contiguous block of the same activity code       | 51       | 18         | 919        | 60  |
| USC-HAD       | hip IMU, accelerometer + gyroscope                              | one `.mat` file (one trial)                      | 14       | 12         | 840        | 30  |
| OPPORTUNITY   | 5 body-worn IMUs (back, upper/lower arms), acc + gyro + mag     | contiguous block of the same `Locomotion` label  | 4        | 4          | 3620       | 225 |

Dataset-specific choices, documented in detail in each `extract.py` docstring:

- **BiMoVE**: rotation angles (0–360° with wraparound) are unwrapped before computing
  the features. The idle `defaultActivity` is excluded. Options `--no-unwrap`,
  `--dedup` and `--include-default` are available.
- **PAMAP2**: orientation columns are dropped (declared invalid by the authors).
  Transient activity 0 is excluded. The execution counter is shared between the
  `Protocol/` and `Optional/` files of a subject, so that the pivot never merges two
  executions. No activity reaches 20 executions, so PAMAP2 has no coverage summary.
- **UCI HAR**: the dataset only provides 2.56 s windows with 50 % overlap. The
  continuous signal of each block is rebuilt without duplicating the overlapping
  samples. The 561 precomputed features are not used.
- **WISDM**: the four device/sensor files of a subject record the same session in
  parallel. A few subject/activity pairs miss a whole sensor file in the raw release,
  and those executions are dropped (932 → 919).
- **USC-HAD**: subject, activity and trial are read from the **file path**, not from
  the metadata inside the `.mat` files, which contain typos and colliding trial numbers.
- **OPPORTUNITY**: only the body-worn IMUs are used. Object and ambient sensors are
  excluded, as are quaternions. The activity label is `Locomotion` (stand / walk / sit /
  lie). The unlabeled class 0 is excluded. A wireless dropout at the end of
  `S2-ADL1.dat` produces 33 all-NaN executions, which are dropped (3653 → 3620).

`tools/summarize_dataset.py` prints a descriptive overview of any extracted dataset:
users, activities, sensors, executions per user and per user × activity, and durations.

```bash
python tools/summarize_dataset.py pamap2 wisdm
```

## Running single scripts

Every script has `--help`. Some useful entry points:

```bash
# feature extraction only, with explicit paths
python datasets/pamap2/extract.py --dataset data/pamap2 --out results/pamap2/scalar_metrics.csv

# pseudo-replication diagnosis only (no pivot)
python analysis/detect_replication.py results/pamap2/scalar_metrics.csv --id-cols user execution --group-col activity

# full per-dataset analysis with custom thresholds
python analysis/report.py run results/pamap2 --min-n-class 10 --min-duration-s 5

# rebuild the cross-dataset outputs from existing reports (run inside results/)
cd results && python ../analysis/report.py final bimove uci_har wisdm usc_had opportunity --out-dir final
```

The analysis scripts work on **any** wide CSV with a group column and numeric features,
not only on HAR data. For example:

```bash
python analysis/permanova.py my_wide.csv --group-col condition --feature-cols f1 f2 f3 --output-dir out/
python analysis/accumulation_curve.py my_wide.csv --group-col condition --feature-cols f1 f2 f3
```

Read [`docs/interpretation-guide.md`](docs/interpretation-guide.md) before interpreting
PERMANOVA and PERMDISP results on new data.

## Adding a new dataset

1. Create `datasets/<name>/extract.py`. It must write a long CSV with the [common
   schema](#1-extraction-a-common-long-format) to `--out` and read the raw data from
   `--dataset`. Copy an existing parser as a template: PAMAP2 shows label-block
   segmentation, USC-HAD shows one file per execution. Make sure that
   `(user, execution, activity)` identifies **one** execution, or the pivot will merge
   rows.
2. Register it in `run_pipeline.py`: add the name to `ALL_DATASETS` and the raw
   sub-folder to `RAW_SUBDIR`.
3. Optionally, add an entry to `DATASETS` in `datasets/download.py` (URL, marker file,
   extractor function) so that it can be downloaded automatically.
4. Optionally, give it a fixed colour and marker in `STYLE` in `analysis/report.py`.
   Unknown datasets get a fallback style.
5. Run `python run_pipeline.py <name>`.

## Self-tests

`tests/` contains one self-test per analysis module. Each test runs on synthetic data
with known answers: hand-computed cases, closed-form values and reference values from
`vegan` / `scikit-bio`. Run the tests before trusting results on a new machine:

```bash
python run_pipeline.py --test          # all of them
python tests/verify_pairwise.py        # a single one
```

Each test prints `ALL TESTS OK` and exits with code 0 on success.

## Known limitations

- **Executions are not homogeneous across datasets.** The execution unit is the native
  one of each dataset (a trial, a label block, a rebuilt block of windows).
- **`energy` grows with duration**, so the execution length enters the features.
  `--min-duration-s` (in `report.py run`) can filter out short executions.
- **Subjects are not exchangeable.** The inter-activity PERMANOVA permutes
  executions freely, although executions of the same subject are dependent. Permutations
  restricted within subjects are not implemented.
- **Feature count differs across datasets** (p from 30 to 225). R²_adj corrects for n
  and g, not for p, so p is reported for every dataset.
- **The discovery rate depends on n on purpose** (it measures coverage). There is no
  subsampling to a common n.
- PERMANOVA also reacts to dispersion differences. This is why ambiguous pairs are
  flagged with PERMDISP.
- PERMDISP permutes the group labels, while `vegan::permutest.betadisper` permutes
  residuals. The statistic is identical but p-values can differ slightly.

## Troubleshooting

- **`ModuleNotFoundError: numpy`** (or pandas, scipy, matplotlib): activate the
  virtual environment and run `pip install -r requirements.txt`.
- **SSL / certificate errors when downloading on macOS**: run the `Install
  Certificates.command` that ships with the python.org installer, or download the
  archive in a browser. Save it as `data/_downloads/<name>.zip` and re-run
  `python datasets/download.py <name>`: the existing archive is reused.
- **A download was interrupted**: delete `data/_downloads/<name>.zip.part` (or the
  incomplete `.zip`) and run the command again.
- **`SKIPPED - raw data not found`**: the extracted layout does not match the table in
  [Getting the data](#getting-the-data). Check the folder names, or pass
  `--data-dir`.
- **Slow runs**: use `--jobs N` to process datasets in parallel, or `--quick` to check
  the setup first.

## References

Methods

- Anderson, M. J. (2001). A new method for non-parametric multivariate analysis of
  variance. *Austral Ecology*, 26, 32–46.
- Anderson, M. J. (2006). Distance-based tests for homogeneity of multivariate
  dispersions. *Biometrics*, 62, 245–253.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure.
  *Scandinavian Journal of Statistics*, 6, 65–70.
- Reference implementations used to verify the code: R `vegan` (`adonis2`,
  `betadisper`, `RsquareAdj`), `pairwiseAdonis`, and `scikit-bio`
  (`skbio.stats.distance.permanova` / `permdisp`).

Datasets

- **PAMAP2**: Reiss, A., & Stricker, D. (2012). Introducing a new benchmarked dataset
  for activity monitoring. *ISWC 2012*.
- **UCI HAR**: Anguita, D., Ghio, A., Oneto, L., Parra, X., & Reyes-Ortiz, J. L.
  (2013). A public domain dataset for human activity recognition using smartphones.
  *ESANN 2013*.
- **WISDM**: Weiss, G. M. (2019). WISDM Smartphone and Smartwatch Activity and
  Biometrics Dataset. UCI Machine Learning Repository.
- **USC-HAD**: Zhang, M., & Sawchuk, A. A. (2012). USC-HAD: A daily activity dataset
  for ubiquitous activity recognition using wearable sensors. *UbiComp 2012*.
- **OPPORTUNITY**: Roggen, D. et al. (2010). Collecting complex activity datasets in
  highly rich networked sensor environments. *INSS 2010*. Chavarriaga, R. et al. (2013).
  The Opportunity challenge: a benchmark database for on-body sensor-based activity
  recognition. *Pattern Recognition Letters*, 34(15), 2033–2042.

Each dataset is distributed under its own license by its authors. This repository does
not redistribute any data.

## Contact

**Francesco Grimaldi** 

[![Email](https://img.shields.io/badge/Email-francesco.grimaldi3@unina.it-D14836?logo=gmail&logoColor=white)](mailto:francesco.grimaldi3@unina.it)
[![Email](https://img.shields.io/badge/Email-fr.grimaldi@outlook.com-D14836?logo=gmail&logoColor=white)](mailto:fr.grimaldi@outlook.com)