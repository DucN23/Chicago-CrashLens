# Chicago CrashLens

Chicago CrashLens is a CS 483 data-mining project for analyzing and modeling
traffic crashes reported by the Chicago Police Department. The project:

- describes patterns in injury-related crashes;
- compares logistic regression and random forest classifiers;
- integrates vehicle and person record counts by crash ID for descriptive analysis; and
- fits a separate, exposure-weighted daily crash-risk model for Chicago community areas.

The injury models answer: **which crash characteristics are associated with an
injury given that a crash was reported?** They do not estimate the probability
that a crash occurs.

## Data sources

- [Chicago Traffic Crashes - Crashes](https://data.cityofchicago.org/Transportation/Traffic-Crashes-Crashes/85ca-t3if/about_data)
- [Chicago Traffic Crashes - Vehicles](https://data.cityofchicago.org/Transportation/Traffic-Crashes-Vehicles/68nd-jvt3/about_data)
- [Chicago Traffic Crashes - People](https://data.cityofchicago.org/Transportation/Traffic-Crashes-People/u6pd-qa9d/about_data)
- [Average Daily Traffic Counts](https://data.cityofchicago.org/Transportation/Average-Daily-Traffic-Counts/gc7y-n4xa)
- [Community Area Boundaries](https://data.cityofchicago.org/Facilities-Geographic-Boundaries/Boundaries-Community-Areas/igwz-8jzy)

The source data is publicly available through the Chicago Data Portal. Reuse
is subject to the City's Terms of Use.

## Project workflow

```text
Crashes API
    |
    +--> prepare ---> descriptive EDA ---> injury model comparison
    |
    +--> Vehicles + People ---> aggregate by crash ID ---> descriptive integration

Traffic counts + community boundaries + crashes
    |
    +--> daily community-area Poisson model + forecast
```

## Setup

Run these commands from the `Chicago-CrashLens` directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

## Quick start

Download a crash snapshot and the related vehicle and person records:

```bash
python -m crashlens download \
  --start-date 2018-01-01 \
  --end-date 2026-01-01
```

The end date is exclusive, so the example covers the complete 2018-2025
calendar period. A custom end date can be supplied, but the same snapshot
window should be used for all later steps.

Prepare and analyze the crash-level data:

```bash
python -m crashlens prepare
python -m crashlens analyze
python -m crashlens train
```

Use `python -m crashlens <command> --help` to view paths and command options.

## Download commands

The default download fetches crashes, vehicles, and people:

```bash
python -m crashlens download --start-date 2018-01-01 --end-date 2026-01-01
```

Crashes are saved to `data/raw/crashes.csv`. Each completed CSV has a
corresponding `.source.json` manifest containing the source URL, retrieval
time, date window, and row count.

For only a crash snapshot:

```bash
python -m crashlens download --crashes-only \
  --start-date 2018-01-01 --end-date 2026-01-01
```

If a crash snapshot and `data/raw/crashes.source.json` already exist, download
only the related datasets:

```bash
python -m crashlens download --related-only
```

Related downloads use the date window recorded in the crash source manifest.
Interrupted crash downloads leave a `.part` file and resume when the same
download command is run again. Use only completed CSV files for analysis.

## Injury analysis and modeling

The prepared table contains one row per valid, unique crash. The target is:

```text
injury_crash = 1 if injuries_total > 0, otherwise 0
```

The predictors are:

- crash hour, day of week, and month;
- posted speed limit;
- weather, lighting, roadway surface, and intersection indicators; and
- an approximately 1-km location cell derived from coordinates.

Injury counts, severity fields, crash type, identifiers, and contributory
causes are excluded to reduce outcome leakage. Unknown categories remain an
explicit `"Unknown"` category. Numeric speed limits outside the accepted range
are set to missing and then median-imputed using training data.

Two class-weighted pipelines are trained:

- logistic regression with one-hot preprocessing; and
- random forest with 100 trees and a maximum depth of 18.

The data is sorted by timestamp and split at the 80% timestamp boundary.
Records earlier than that boundary form the training period; records on or
after it form the held-out test period. Test rows are never included in
training or preprocessing fit values.

By default, training is sampled to at most 100,000 rows, stratified by the
outcome, to keep the random forest practical. The test period is not sampled.
Use all available training rows with:

```bash
python -m crashlens train --max-train-rows 0
```

The evaluation reports accuracy, ROC-AUC, average precision, balanced
accuracy, precision, recall, F1, and the confusion matrix. Because the target
is imbalanced, the majority baseline and precision/recall trade-off should be
considered in addition to accuracy.

## Vehicles and people integration

After exporting or downloading `vehicles.csv` and `people.csv`, run:

```bash
python -m crashlens integrate
```

The integration command:

- reads both related files in chunks;
- counts vehicle and person records per `crash_record_id`;
- left joins the counts to unique crash records; and
- writes descriptive injury-share tables.

Missing joins are labeled unmatched, and source-row counts are retained in the
quality report. These values are record counts, not established counts of
distinct vehicles or people. Related-record counts are excluded from classifier
training because their availability before a crash is not guaranteed.

## Daily neighborhood crash-risk model

The optional risk model uses monitored traffic counts and community-area
boundaries to estimate the daily reported-crash count in areas with observed
sensor coverage.

```bash
python -m crashlens download-exposure
python -m crashlens risk --forecast-days 30
```

The exposure workflow:

1. downloads 30-day-average traffic counts and Chicago community boundaries;
2. multiplies each monitored segment's average vehicle count by segment length;
3. aggregates exposure and crash counts by community area and date;
4. fits an exposure-weighted Poisson regression; and
5. evaluates the latest 20% of dates and forecasts 30 future days.

For forecasts, the model holds each area's mean observed exposure over the
latest 30 calendar days constant. Output includes expected crash counts,
exposure-normalized rates, and the modeled probability of at least one crash.

**Important limitation:** traffic counts cover monitored roadway segments, not
all roads or all vehicle trips. This is a partial-coverage proxy, not a
citywide crash probability or a complete exposure-adjusted safety ranking.
Coverage and monitor quality differ across areas.

## Outputs

| Path | Description |
|---|---|
| `data/raw/crashes.csv` | Downloaded crash snapshot |
| `data/raw/vehicles.csv` | Downloaded vehicle records |
| `data/raw/people.csv` | Downloaded person records |
| `data/raw/traffic_counts.csv` | Downloaded monitored traffic counts |
| `data/raw/community_areas.json` | Community-area boundary geometry |
| `data/raw/*.source.json` | Download metadata and source windows |
| `data/processed/crashes_model.csv` | Crash-level modeling table |
| `data/processed/crashes_model.quality.json` | Preparation exclusions and quality counts |
| `outputs/eda/summary.json` | Analysis period, row count, prevalence, and missingness |
| `outputs/eda/by_*.csv` | Descriptive counts and injury shares |
| `outputs/eda/*.png` | EDA charts |
| `outputs/metrics.json` | Chronological classifier and baseline metrics |
| `outputs/*.joblib` | Fitted injury-classifier pipelines |
| `outputs/feature_importance.csv` | Held-out permutation importance |
| `outputs/model_comparison.png` | Classifier metric comparison |
| `outputs/feature_importance.png` | Permutation-importance chart |
| `outputs/integrated/` | Related-record counts and descriptive injury shares |
| `outputs/risk/risk_metrics.json` | Risk-model holdout metrics and coverage notes |
| `outputs/risk/risk_forecast.csv` | 30-day community-area forecast |
| `outputs/risk/risk_holdout_predictions.csv` | Held-out area-day predictions |
| `outputs/risk/daily_neighborhood_risk.joblib` | Fitted Poisson risk pipeline |

Generated outputs are not calibrated probability guarantees. Class weights
improve minority-class training but do not convert model scores into reliable
real-world probabilities. Review metrics and coverage data before interpreting
results.

## Tests

Run the unit and end-to-end workflow tests with:

```bash
python -m unittest discover -s tests
```

## Interpretation and limitations

- Records cover crashes reported to the Chicago Police Department and may not
  represent every crash or agency jurisdiction.
- Weather, lighting, surface, and location fields are recorded measurements
  that may contain reporting errors or missing values.
- Crash counts and injury shares are not exposure-adjusted unless the separate
  traffic-count model is used.
- Results describe historical associations and are not causal claims.
- The separate traffic-count model has sparse, monitored-segment coverage and
  should be interpreted as a relative partial-coverage estimate.

See [EDA.md](EDA.md) for the exploratory findings and [data_selection.md](data_selection.md)
for the original project data-selection plan.
