from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from crashlens.data import FEATURE_COLUMNS, SOURCE_COLUMNS, prepare_crashes
from crashlens.modeling import train_and_evaluate


class PrepareCrashesTests(unittest.TestCase):
    def test_builds_one_row_per_crash_and_excludes_outcome_fields(self) -> None:
        source = pd.DataFrame(
            [
                {
                    "crash_record_id": "a",
                    "crash_date": "2024-01-01T02:00:00",
                    "posted_speed_limit": "30",
                    "weather_condition": "CLEAR",
                    "lighting_condition": "DARKNESS",
                    "roadway_surface_cond": "DRY",
                    "intersection_related_i": "Y",
                    "injuries_total": "1",
                    "latitude": "41.881",
                    "longitude": "-87.630",
                },
                {
                    "crash_record_id": "b",
                    "crash_date": "2024-01-02T13:00:00",
                    "posted_speed_limit": "",
                    "weather_condition": "",
                    "lighting_condition": "DAYLIGHT",
                    "roadway_surface_cond": "WET",
                    "intersection_related_i": "",
                    "injuries_total": "0",
                    "latitude": "",
                    "longitude": "",
                },
                {
                    "crash_record_id": "c",
                    "crash_date": "2024-01-03T13:00:00",
                    "posted_speed_limit": "25",
                    "weather_condition": "CLEAR",
                    "lighting_condition": "DAYLIGHT",
                    "roadway_surface_cond": "DRY",
                    "intersection_related_i": "N",
                    "injuries_total": "",
                    "latitude": "41.8",
                    "longitude": "-87.6",
                },
            ],
            columns=SOURCE_COLUMNS,
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            input_path = Path(temporary_directory) / "raw.csv"
            output_path = Path(temporary_directory) / "prepared" / "data.csv"
            source.to_csv(input_path, index=False)
            count = prepare_crashes(input_path, output_path)
            prepared = pd.read_csv(output_path)

        self.assertEqual(count, 2)
        self.assertEqual(prepared["injury_crash"].tolist(), [1, 0])
        self.assertEqual(prepared.loc[1, "weather_condition"], "Unknown")
        self.assertEqual(prepared.loc[1, "location_cell"], "Unknown")
        self.assertNotIn("injuries_total", prepared.columns)
        self.assertNotIn("crash_record_id", prepared.columns)
        self.assertEqual(set(FEATURE_COLUMNS).difference(prepared.columns), set())


class ModelingTests(unittest.TestCase):
    def test_models_train_and_report_both_classes_on_chronological_holdout(self) -> None:
        rows = []
        for index in range(40):
            injured = int(index % 4 == 0)
            rows.append(
                {
                    "crash_date": pd.Timestamp("2020-01-01") + pd.Timedelta(days=index),
                    "hour": str(index % 24),
                    "day_of_week": str(index % 7),
                    "month": str(index % 12 + 1),
                    "weather_condition": "RAIN" if injured else "CLEAR",
                    "lighting_condition": "DARKNESS" if index % 2 else "DAYLIGHT",
                    "roadway_surface_cond": "WET" if injured else "DRY",
                    "intersection_related_i": "Y" if index % 3 else "N",
                    "location_cell": f"cell-{index % 5}",
                    "posted_speed_limit": 30 + index % 3 * 10,
                    "injury_crash": injured,
                }
            )
        data = pd.DataFrame(rows)

        with tempfile.TemporaryDirectory() as temporary_directory:
            input_path = Path(temporary_directory) / "prepared.csv"
            output_dir = Path(temporary_directory) / "outputs"
            data.to_csv(input_path, index=False)
            report = train_and_evaluate(input_path, output_dir, max_train_rows=0)

            self.assertTrue((output_dir / "metrics.json").exists())
            self.assertTrue((output_dir / "logistic_regression.joblib").exists())
            self.assertTrue((output_dir / "random_forest.joblib").exists())

        self.assertEqual(report["test_period"]["rows"], 8)
        self.assertLess(
            pd.Timestamp(report["training_period"]["end"]),
            pd.Timestamp(report["test_period"]["start"]),
        )
        self.assertEqual(
            set(report["models"]), {"logistic_regression", "random_forest"}
        )
        for metrics in report["models"].values():
            self.assertGreaterEqual(metrics["roc_auc"], 0)
            self.assertEqual(len(metrics["confusion_matrix_labels_0_1"]), 2)


if __name__ == "__main__":
    unittest.main()
