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
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance
from sklearn.dummy import DummyClassifier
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
        "accuracy": float(accuracy_score(target, predictions)),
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



def _plot_evaluation(metrics: dict, importance: pd.DataFrame, output_dir: Path) -> None:
    """Save model comparison and permutation-importance plots."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scores = pd.DataFrame({"majority_baseline": metrics["majority_baseline"], **metrics["models"]}).T
    fields = ["accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"]
    score_table = scores[fields].rename_axis("model").reset_index()
    fig, ax = plt.subplots(figsize=(11, 5), layout='constrained')
    score_table.set_index('model')[fields].astype(float).T.plot.bar(ax=ax, rot=25)
    ax.set_ylim(0, 1.05); ax.set_ylabel('Score'); ax.set_title('Chronological holdout: model comparison')
    fig.savefig(output_dir / 'model_comparison.png', dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 6), layout='constrained')
    importance.pivot(index='feature', columns='model', values='mean_auc_drop').plot.barh(ax=ax)
    ax.axvline(0, color='black', linewidth=.8); ax.set_xlabel('ROC-AUC drop after shuffling'); ax.set_title('Held-out permutation importance')
    fig.savefig(output_dir / 'feature_importance.png', dpi=150); plt.close(fig)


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

    dummy = DummyClassifier(strategy="most_frequent").fit(x_train, y_train)
    report["majority_baseline"] = _score_model(dummy, x_test, y_test)
    if len(x_test) > 5000:
        x_imp, _, y_imp, _ = train_test_split(x_test, y_test, train_size=5000,
                                               stratify=y_test, random_state=42)
    else:
        x_imp, y_imp = x_test, y_test
    importance_rows = []
    report["importance"] = {"method": "held-out permutation, ROC-AUC drop", "rows": len(x_imp), "repeats": 3}
    for name, model in models.items():
        model.fit(x_train, y_train)
        report["models"][name] = _score_model(model, x_test, y_test)
        joblib.dump(model, output_dir / f"{name}.joblib")
        importance = permutation_importance(model, x_imp, y_imp, scoring="roc_auc",
                                            n_repeats=3, random_state=42, n_jobs=1)
        for feature, mean, std in zip(FEATURE_COLUMNS, importance.importances_mean, importance.importances_std):
            importance_rows.append({"model": name, "feature": feature,
                                    "mean_auc_drop": float(mean), "std_auc_drop": float(std)})
    importance_table = pd.DataFrame(importance_rows)
    importance_table.to_csv(output_dir / "feature_importance.csv", index=False)

    with (output_dir / "metrics.json").open("w", encoding="utf-8") as report_file:
        json.dump(report, report_file, indent=2)
        report_file.write("\n")
    _plot_evaluation(report, importance_table, output_dir)
    return report
