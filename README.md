# Chicago CrashLens

CS 483 data-mining project exploring which time, weather, roadway, and location
factors are associated with injury-related Chicago traffic crashes.

## Set up

From this directory, create and activate a virtual environment, then install
the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\activate`.

## Run the starter pipeline

Download a snapshot of the City of Chicago crash dataset (starting at the
citywide-coverage period described in the data plan):

```bash
python -m crashlens download --start-date 2018-01-01 --end-date 2026-01-01
```

The download is paginated through the public Chicago Data Portal API. It writes
only the fields used for this crash-level baseline to `data/raw/crashes.csv`.
For a smaller test run, supply `--end-date YYYY-MM-DD`. The API data can be
amended over time; record the date of your download when reporting results.

Build the analysis table and train/evaluate both models:

```bash
python -m crashlens prepare
python -m crashlens analyze
python -m crashlens train
```

The prepared table is written to `data/processed/crashes_model.csv`. Training
uses the earliest 80% of crashes for training and the latest 20% for testing,
keeping identical crash timestamps on the same side of the split.
By default, up to 100,000 training rows are sampled (stratified by outcome) to
keep the random forest practical on a student computer; the test period is not
sampled. Set `--max-train-rows 0` to use all training rows:

```bash
python -m crashlens train --max-train-rows 0
```

Evaluation metrics and fitted pipelines are saved under `outputs/`. The report
includes ROC-AUC, average precision, balanced accuracy, precision, recall, F1,
and the confusion matrix. Compare the models on the same held-out period, and
discuss the precision/recall trade-off rather than relying on accuracy alone.

Each command supports `--help` for paths and options.

## Daily neighborhood crash-risk estimates

The injury classifiers above estimate injury likelihood **given that a crash was
reported**. To estimate where and when reported crashes may be more frequent,
download Chicago's monitored traffic counts and community-area boundaries, then
fit the separate exposure-weighted count model:

```bash
python -m crashlens download-exposure
python -m crashlens risk --forecast-days 30
```

The exposure data contains daily 30-day-average vehicle counts for monitored
road segments. The model multiplies each count by its segment length to estimate
observed vehicle-kilometers, aggregates both exposure and reported crashes by
community area and day, and fits a Poisson regression. It evaluates on the
latest 20% of dates and writes held-out estimates, a 30-day forecast, metrics,
and the fitted model under `outputs/risk/`. Forecasts assume each area's mean
observed exposure over the latest 30 days stays constant. Forecast rows include
an exposure-normalized rate and expected crash count; the modeled probability
of at least one crash may be close to one in busy areas, so use the rate/count
to compare relative hotspots.

**Important limitation:** traffic counts cover monitored segments, not every
road. The result is a partial-coverage proxy, not a citywide crash probability
or an exposure-adjusted risk rate. Sensor coverage and underreporting may vary
by area. See `risk_metrics.json` for coverage notes and data-quality counts.

## Modeling choices and interpretation

- One row represents one crash. The target is `injuries_total > 0`.
- Predictors are crash hour, day of week, month, posted speed limit, weather,
  lighting, roadway surface, intersection indicator, and an approximately
  1-km location cell derived from coordinates.
- Injury counts, severity fields, crash type, crash identifiers, and
  contributory causes are excluded from predictors to avoid target leakage or
  using information that may be determined during/after the crash.
- Unknown categorical values are retained as an explicit category; missing
  numeric speed limits are imputed from training data.
- The logistic regression and random forest use class weights to account for
  the minority injury class. The test period remains untouched during training.

The injury baseline estimates the likelihood of injury **conditional on a
crash being reported**; it does not estimate the chance of a crash occurring.
Its crash counts and injury shares by location are not exposure-adjusted because
traffic volume and road-user exposure are not included. The records cover
crashes reported to CPD, and weather/road information is officer-reported.

The separate daily neighborhood model uses Chicago's Average Daily Traffic
Counts dataset for an exposure proxy. Those counts begin in 2022 in the queried
data, are rolling 30-day averages, and only cover monitored roadway segments.
The city notes that data accuracy and consistency are higher from May 2026.
Forecasts should therefore be interpreted as relative estimates for areas with
observed monitor coverage, not comprehensive neighborhood safety probabilities.

## People and Vehicles Dataset Integration

The proposal names all three related datasets. The core injury classifiers intentionally use the crash-level table only. To complete the proposed three-dataset analysis, export CSV files from [Vehicles](https://data.cityofchicago.org/Transportation/Traffic-Crashes-Vehicles/68nd-jvt3/about_data) and [People](https://data.cityofchicago.org/Transportation/Traffic-Crashes-People/u6pd-qa9d/about_data), preferably filtered to your crash snapshot's dates. Save them as `data/raw/vehicles.csv` and `data/raw/people.csv` and run:

```bash
python -m crashlens integrate
```

This reads only crash identifiers in chunks, counts related records by ID, and left joins the counts without multiplying the crash rows. A missing match remains unknown. Outputs include join coverage and injury shares by number of related records. These are counts of records, not necessarily distinct people or motor vehicles; they are intentionally excluded from prediction because their availability before a crash is not established. This integration is separate from the classifier training pipeline.

## Final outputs

| Output | Contents |
|---|---|
| `data/processed/crashes_model.quality.json` | Preparation exclusions, unknown locations, source manifest |
| `outputs/eda/summary.json` | Analysis period, sample size, injury prevalence, missingness |
| `outputs/eda/by_*.csv` | Counts and injury shares by time, weather, roadway, location |
| `outputs/eda/location_counts.csv` | High-count geographic cells |
| `outputs/eda/location_injury_share.csv` | Injury-share ranking; minimum group size 100 by default |
| `outputs/eda/time_weather_location.csv` | Joint time-band, weather and cell patterns |
| `outputs/eda/*.png` | Hour, weather, year, geographic-cell charts |
| `outputs/metrics.json` | Same-period classifier and majority-baseline evaluation |
| `outputs/feature_importance.csv` | Held-out ROC-AUC permutation importance, 3 repeats, up to 5,000 rows |
| `outputs/*.joblib` | Fitted injury-classifier pipelines |
| `outputs/model_comparison.png` / `outputs/feature_importance.png` | Final evaluation figures |

Review the generated metrics and figures before interpreting results. Run all commands against the same snapshot and use a fresh output directory or remove old generated outputs to avoid mixing runs. Class-weighted scores are not calibrated probabilities. The minimum group threshold reduces unstable rankings but does not establish statistical significance.

The ZIP contains source code and tests only, not the raw or generated data. Real-data outputs must be generated on a network-enabled machine or using a locally exported snapshot. Synthetic unit test fixtures are not Chicago findings.

## Project layout

```text
crashlens/       Download, preparation, analysis, integration, modeling, and CLI code
tests/           Pipeline, risk, and end-to-end workflow tests
data/raw/        Downloaded source snapshot (not committed)
data/processed/  Prepared modeling table (not committed)
outputs/         Metrics and fitted models (not committed)
```

## Test

```bash
python -m unittest discover -s tests
```
