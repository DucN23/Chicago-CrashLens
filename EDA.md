# Chicago CrashLens — EDA and Data Cleaning

## Data and Method

We used PySpark in Databricks to explore three Chicago Data Portal
datasets covering 2018–2025.

| Dataset | Records |
|---|---:|
| Crashes | 877,922 |
| Vehicles | 1,792,374 |
| People | 1,927,665 |

We checked missing values, duplicates, whitespace, date/numeric conversion
failures, descriptive statistics, categorical frequencies, and IQR outliers.

Crash features included speed limits, injuries, coordinates, weather,
lighting, roadway surface, and intersection indicators. The uploaded
People and Vehicles tables contained only identifiers and dates, limiting
their feature-level analysis.

## Main Findings

- No exact duplicates, repeated record IDs, or nonblank invalid dates
  were found in the three sources.
- Crashes had 1,987 missing injury totals, 7,075 missing values in each
  coordinate field, and 671,642 missing intersection indicators.
- Posted speed limits averaged 28.48 mph, with a standard deviation
  of 5.84 mph. The median and both quartiles were 30 mph.
- Annual crash counts ranged from 92,096 in 2020 to 118,952 in 2018.
  These counts alone do not explain the difference.

![Speed-limit distribution](docs/images/eda3.png)

![Weather distribution](docs/images/eda2.png)

Weather counts describe reported crashes, not crash risk per trip.

## Outlier Checks

We tested numeric features using the 1.5 × IQR rule.

| Feature | Flagged records |
|---|---:|
| Posted speed limit | 230,860 |
| Total injuries | 132,545 |
| Latitude | 55 |
| Longitude | 2,680 |

Speed-limit quartiles were both 30, so IQR flagged every non-30 value.
Injury-count bounds were zero, so positive injuries were flagged.
We retained valid observations rather than automatically removing
statistical outliers.

## Cleaning and Integration

We trimmed strings, standardized categories, checked IDs and dates,
and converted numeric fields. Missing categories became UNKNOWN.
Invalid speed limits and coordinates became null using documented
sanity bounds. Missing intersection indicators were not assumed to mean no.

We excluded 1,987 crashes with invalid/missing injury targets,
leaving **875,935 crashes**. After cleaning, 4,244 speed limits and
7,114 values in each coordinate field were missing.

Numeric imputation is fitted only on training data during modeling.
Logistic regression uses internal standardization; random forests
do not require scaling.

People and Vehicles were aggregated by crash ID before joining.
Every cleaned crash matched both sources. Related-record counts
were excluded from prediction.

![Cleaning counts](docs/images/cleaning1.png)




