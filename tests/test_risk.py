from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from crashlens.risk import prepare_daily_panel, train_daily_risk


def _boundary(area_number: int, name: str, min_longitude: float, max_longitude: float):
    return {
        "area_numbe": str(area_number),
        "community": name,
        "the_geom": {
            "type": "Polygon",
            "coordinates": [
                [
                    [min_longitude, 41.0],
                    [max_longitude, 41.0],
                    [max_longitude, 42.0],
                    [min_longitude, 42.0],
                    [min_longitude, 41.0],
                ]
            ],
        },
    }


class DailyRiskTests(unittest.TestCase):
    def test_builds_zero_crash_area_days_and_maps_crashes_to_areas(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            crashes_path = root / "crashes.csv"
            traffic_path = root / "traffic.csv"
            boundaries_path = root / "community_areas.json"
            boundaries = [_boundary(1, "WEST", -88.0, -87.5)]
            boundaries_path.write_text(json.dumps(boundaries), encoding="utf-8")
            pd.DataFrame(
                [
                    {
                        "crash_record_id": "a",
                        "crash_date": "2024-01-01T12:00:00",
                        "latitude": 41.5,
                        "longitude": -87.75,
                    },
                    {
                        "crash_record_id": "b",
                        "crash_date": "2024-01-01T13:00:00",
                        "latitude": 41.6,
                        "longitude": -87.7,
                    },
                ]
            ).to_csv(crashes_path, index=False)
            pd.DataFrame(
                [
                    {
                        "timestamp": "2024-01-01T00:00:00",
                        "segmentid": "1",
                        "vehiclecount": 1000,
                        "midpointlat": 41.5,
                        "midpointlon": -87.75,
                        "startlat": 41.5,
                        "startlon": -87.8,
                        "endlat": 41.5,
                        "endlon": -87.7,
                    },
                    {
                        "timestamp": "2024-01-02T00:00:00",
                        "segmentid": "1",
                        "vehiclecount": 1000,
                        "midpointlat": 41.5,
                        "midpointlon": -87.75,
                        "startlat": 41.5,
                        "startlon": -87.8,
                        "endlat": 41.5,
                        "endlon": -87.7,
                    },
                ]
            ).to_csv(traffic_path, index=False)

            panel, quality = prepare_daily_panel(
                crashes_path, traffic_path, boundaries_path
            )

        self.assertEqual(panel["crashes"].tolist(), [2, 0])
        self.assertEqual(panel["community_area"].tolist(), ["WEST", "WEST"])
        self.assertTrue(panel["exposure_vehicle_km"].gt(0).all())
        self.assertEqual(quality["crash_records_in_model_panel"], 2)

    def test_trains_holdout_and_writes_future_area_day_predictions(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            crashes_path = root / "crashes.csv"
            traffic_path = root / "traffic.csv"
            boundaries_path = root / "community_areas.json"
            output_dir = root / "outputs"
            boundaries = [
                _boundary(1, "WEST", -88.0, -87.5),
                _boundary(2, "EAST", -87.5, -87.0),
            ]
            boundaries_path.write_text(json.dumps(boundaries), encoding="utf-8")
            crash_rows = []
            traffic_rows = []
            start = pd.Timestamp("2024-01-01")
            for day in range(40):
                timestamp = start + pd.Timedelta(days=day)
                for area_number, longitude in ((1, -87.75), (2, -87.25)):
                    traffic_rows.append(
                        {
                            "timestamp": timestamp.isoformat(),
                            "segmentid": str(area_number),
                            "vehiclecount": 1000,
                            "midpointlat": 41.5,
                            "midpointlon": longitude,
                            "startlat": 41.5,
                            "startlon": longitude - 0.05,
                            "endlat": 41.5,
                            "endlon": longitude + 0.05,
                        }
                    )
                    if (day + area_number) % 7 == 0:
                        crash_rows.append(
                            {
                                "crash_record_id": f"{area_number}-{day}",
                                "crash_date": timestamp.isoformat(),
                                "latitude": 41.5,
                                "longitude": longitude,
                            }
                        )
            pd.DataFrame(crash_rows).to_csv(crashes_path, index=False)
            pd.DataFrame(traffic_rows).to_csv(traffic_path, index=False)

            report = train_daily_risk(
                crashes_path,
                traffic_path,
                boundaries_path,
                output_dir,
                forecast_days=3,
            )
            predictions = pd.read_csv(output_dir / "risk_forecast.csv")
            self.assertTrue((output_dir / "risk_holdout_predictions.csv").exists())
            self.assertTrue((output_dir / "risk_metrics.json").exists())
            self.assertTrue((output_dir / "daily_neighborhood_risk.joblib").exists())

        self.assertEqual(report["forecast"]["area_days"], 6)
        self.assertEqual(len(predictions), 6)
        self.assertTrue(
            predictions["estimated_probability_at_least_one_crash"].between(0, 1).all()
        )
        self.assertTrue(
            predictions["predicted_crashes_per_million_vehicle_km"].ge(0).all()
        )


if __name__ == "__main__":
    unittest.main()
