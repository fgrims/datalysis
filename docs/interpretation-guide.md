# Interpretation guide

Read the relevant section before drawing conclusions from the outputs. Each of
these caveats came from a real mistake caught during development of this
pipeline — they are not hypothetical.

## 1. Pseudo-replication inflates N and contaminates variance estimates

If rows aren't independent trials (e.g. multiple sensor/timepoint rows per
real trial), treating them as independent:
- Inflates the effective sample size used by every test, making p-values
  falsely small (the test believes it has far more independent evidence than
  it does).
- Mixes real inter-trial variability with a different kind of variability
  (e.g. inter-sensor differences) inside what gets reported as "intra-group
  variance" — the reported dispersion no longer means what you think it means.

Always run `detect_replication.py` first. If row counts per (id_cols +
group_col) combination are constant, pivot to wide format before running
anything else. Don't skip this because the data "looks fine" — the effect on
results can be dramatic (in one real case, R² for PERMANOVA moved from 0.4%
to 9.5% after fixing this, and a PERMDISP effect that looked highly
significant across four different metrics disappeared entirely).

## 2. Standardize GLOBALLY, never per group

Every script here standardizes features using the mean/std of the whole
dataset being analyzed in that run (same transform applied to every group).
Never standardize each group separately: that forces every group's variance
to ~1 by construction, which destroys exactly the dispersion differences
PERMDISP is trying to detect. If someone asks to standardize per
group, explain why that would erase the signal rather than doing it.

Consequence: distance-based quantities (e.g. distances to centroid) are only
comparable to each other within a single run using the same group subset and
same standardization reference. If you rerun with a different subset of
groups, the standardization reference changes and those values are no longer
comparable across the two runs.

## 3. p-value vs. R² / effect size

With large N, PERMANOVA will report significant p-values even
for trivial differences — that is expected and does not by itself mean the
effect matters. Always report R² (PERMANOVA) alongside the p-value, and
explain both: p-value answers "is this detectable", R² answers "is this
substantial". A p-value near 0 with R² under 1-2% is common and should be
described as such, not oversold as "groups are very different".

## 4. PERMANOVA needs PERMDISP as a diagnostic, not a gatekeeper

PERMANOVA is always valid to run (it doesn't assume homogeneous dispersion
the way MANOVA does) — don't treat PERMDISP as a precondition you must
pass before PERMANOVA is "allowed". The correct logical order is the reverse:
run PERMANOVA first; then use PERMDISP to judge how much to trust that a
significant PERMANOVA result reflects genuine centroid separation rather
than an artifact of unequal dispersion combined with unequal group sizes.
A non-significant PERMDISP strengthens confidence in a significant PERMANOVA
result; a significant PERMDISP means the PERMANOVA result should be
qualified (see the report's "Overall reading" section, generated
automatically by `permanova.py`).

## 5. The accumulation curve, not a variance-vs-samplesize curve

If asked to show whether a sample "covers" the range of variation in a
category, do NOT plot a variance-based quantity against
subsample size. Variance estimators are unbiased at any sample size ≥ 2, so
that curve will look flat almost immediately regardless of whether the full
sample under-represents the true population — it cannot detect
undersampling. Use `accumulation_curve.py` instead, which counts a strictly
growing "distinct patterns discovered" quantity (a leader-clustering
accumulation curve, the same idea as a species-accumulation curve in
ecology). A plateau in THIS curve is real evidence; a plateau in a
variance-vs-samplesize curve is not.

## 6. The accumulation curve's tau is arbitrary — always check robustness

`tau` (the distance threshold defining "same pattern") is a percentile of
intra-group pairwise distances, chosen by the analyst. It is not derived
from theory. Always run at several percentiles (default: 10th/15th/25th) and
check that the qualitative conclusion (which groups saturate sooner or
later) is stable across them — `accumulation_curve.py` produces a comparison
plot for exactly this check. If the ranking of groups flips depending on
tau, say so explicitly rather than reporting a single threshold's result as
if it were definitive.

## 7. The tail discovery rate describes the sample you have, not the future

`tail_discovery_rate()` measures, within the collected sample and using a
random reordering, how often the last ~20% of processed rows opened a new
pattern. It is tempting to phrase this as "the probability a new observation
reveals something new" — but that extrapolation assumes future observations
resemble the tail of the current sample (same population, same conditions).
State the result as a property of the sample in hand ("in this sample,
roughly X% of rows late in a random ordering opened a new pattern") rather
than as a forward-looking probability, unless the user has separately
justified that assumption.

## 8. Report interpretation prose in chat, not in every markdown file

Users may not want lengthy methodology explanations baked into every
generated report — keep report files to setup + numeric results + a short
conclusion line, and put the fuller "here's what this means and why"
discussion in the chat response instead. Ask if unsure; don't assume either
way for a brand-new dataset.
