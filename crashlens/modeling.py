"""Train and evaluate baseline injury-crash classifiers."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from crashlens.data import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
)


def _build_pipeline(classifier: object) -> Pipeline:
    preprocessing = ColumnTransformer(
        transformers=[
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
            (
                "numeric",
                Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))]),
                NUMERIC_FEATURES,
            ),
        ]
    )
    return Pipeline(
        steps=[("preprocessing", preprocessing), ("classifier", classifier)]
    )


def _score_model(model: Pipeline, features: pd.DataFrame, target: pd.Series) -> dict:
    predictions = model.predict(features)
    probabilities = model.predict_proba(features)[:, 1]
    return {
        "roc_auc": float(roc_auc_score(target, probabilities)),
        "average_precision": float(average_precision_score(target, probabilities)),
        "balanced_accuracy": float(balanced_accuracy_score(target, predictions)),
        "precision": float(precision_score(target, predictions, zero_division=0)),
        "recall": float(recall_score(target, predictions, zero_division=0)),
        "f1": float(f1_score(target, predictions, zero_division=0)),
        "confusion_matrix_labels_0_1": confusion_matrix(
            target, predictions, labels=[0, 1]
        ).tolist(),
    }


def train_and_evaluate(
    input_path: Path,
    output_dir: Path,
    max_train_rows: int = 100_000,
) -> dict:
    """Use a chronological holdout and write metrics plus fitted model pipelines."""
    if max_train_rows < 0:
        raise ValueError("max_train_rows must be zero (all rows) or a positive integer")

    data = pd.read_csv(input_path, parse_dates=["crash_date"])
    required = {"crash_date", *FEATURE_COLUMNS, TARGET_COLUMN}
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"Prepared CSV is missing required columns: {', '.join(missing)}")
    data = data.sort_values("crash_date").reset_index(drop=True)
    if len(data) < 10:
        raise ValueError("At least 10 prepared crash records are required")

    split_index = int(len(data) * 0.8)
    split_timestamp = data.iloc[split_index]["crash_date"]
    training = data.loc[data["crash_date"] < split_timestamp]
    testing = data.loc[data["crash_date"] >= split_timestamp]
    if training[TARGET_COLUMN].nunique() != 2 or testing[TARGET_COLUMN].nunique() != 2:
        raise ValueError(
            "Both train and test periods must contain injured and non-injured crashes"
        )

    total_training_rows = len(training)
    training_start = training["crash_date"].min().isoformat()
    training_end = training["crash_date"].max().isoformat()
    if max_train_rows and len(training) > max_train_rows:
        training, _ = train_test_split(
            training,
            train_size=max_train_rows,
            random_state=42,
            stratify=training[TARGET_COLUMN],
        )

    x_train = training[FEATURE_COLUMNS].copy()
    y_train = training[TARGET_COLUMN].astype(int)
    x_test = testing[FEATURE_COLUMNS].copy()
    y_test = testing[TARGET_COLUMN].astype(int)
    for column in CATEGORICAL_FEATURES:
        x_train[column] = x_train[column].fillna("Unknown").astype(str)
        x_test[column] = x_test[column].fillna("Unknown").astype(str)

    models = {
        "logistic_regression": _build_pipeline(
            LogisticRegression(max_iter=1_000, class_weight="balanced")
        ),
        "random_forest": _build_pipeline(
            RandomForestClassifier(
                n_estimators=100,
                max_depth=18,
                min_samples_leaf=5,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=42,
            )
        ),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "split": "chronological 80/20",
        "training_period": {
            "start": training_start,
            "end": training_end,
            "rows_used": len(training),
            "rows_available": total_training_rows,
        },
        "test_period": {
            "start": testing["crash_date"].min().isoformat(),
            "end": testing["crash_date"].max().isoformat(),
            "rows": len(testing),
            "injury_prevalence": float(y_test.mean()),
        },
        "models": {},
    }

    for name, model in models.items():
        model.fit(x_train, y_train)
        report["models"][name] = _score_model(model, x_test, y_test)
        joblib.dump(model, output_dir / f"{name}.joblib")

    with (output_dir / "metrics.json").open("w", encoding="utf-8") as report_file:
        json.dump(report, report_file, indent=2)
        report_file.write("\n")
    return report
