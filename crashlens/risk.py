"""Estimate daily community-area crash rates using monitored traffic exposure."""

from __future__ import annotations

import csv
import json
import math
from datetime import date
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import requests
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import mean_absolute_error, mean_poisson_deviance, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

TRAFFIC_DATASET_ID = "gc7y-n4xa"
TRAFFIC_API_URL = f"https://data.cityofchicago.org/resource/{TRAFFIC_DATASET_ID}.json"
COMMUNITY_AREAS_DATASET_ID = "igwz-8jzy"
COMMUNITY_AREAS_API_URL = (
    f"https://data.cityofchicago.org/resource/{COMMUNITY_AREAS_DATASET_ID}.json"
)
PAGE_SIZE = 50_000
GRID_SIZE = 0.05
EXPOSURE_SCALE = 1_000_000.0
TRAFFIC_COLUMNS = [
    "timestamp",
    "segmentid",
    "vehiclecount",
    "midpointlat",
    "midpointlon",
    "startlat",
    "startlon",
    "endlat",
    "endlon",
    "recordid",
]


def download_traffic_exposure(
    output_path: Path,
    boundaries_path: Path,
    start_date: str = "2022-07-28",
    end_date: str | None = None,
    page_size: int = PAGE_SIZE,
) -> int:
    """Download Chicago's monitored-road ADT records and community boundaries."""
    start = date.fromisoformat(start_date)
    if end_date and date.fromisoformat(end_date) <= start:
        raise ValueError("end_date must be later than start_date")
    if page_size < 1 or page_size > PAGE_SIZE:
        raise ValueError(f"page_size must be between 1 and {PAGE_SIZE}")

    with requests.Session() as session:
        boundary_response = session.get(
            COMMUNITY_AREAS_API_URL,
            params={
                "$select": "area_numbe,community,the_geom",
                "$limit": 100,
                "$order": "area_numbe",
            },
            timeout=120,
        )
        boundary_response.raise_for_status()
        boundaries: Any = boundary_response.json()
        if not isinstance(boundaries, list) or not boundaries:
            raise ValueError("Chicago Data Portal returned no community boundaries")
        if any(
            not isinstance(row, dict)
            or not row.get("area_numbe")
            or not row.get("community")
            or not isinstance(row.get("the_geom"), dict)
            for row in boundaries
        ):
            raise ValueError("Chicago Data Portal returned malformed community boundaries")

        boundaries_path.parent.mkdir(parents=True, exist_ok=True)
        with boundaries_path.open("w", encoding="utf-8") as boundary_file:
            json.dump(boundaries, boundary_file)

        where_parts = [f"timestamp >= '{start_date}T00:00:00'"]
        if end_date:
            where_parts.append(f"timestamp < '{end_date}T00:00:00'")
        params = {
            "$select": ",".join(TRAFFIC_COLUMNS),
            "$where": " AND ".join(where_parts),
            "$order": "timestamp,segmentid,recordid",
            "$limit": page_size,
        }

        output_path.parent.mkdir(parents=True, exist_ok=True)
        rows_written = 0
        with output_path.open("w", newline="", encoding="utf-8") as output_file:
            writer = csv.DictWriter(output_file, fieldnames=TRAFFIC_COLUMNS)
            writer.writeheader()
            offset = 0
            while True:
                page_params = {**params, "$offset": offset}
                response = session.get(
                    TRAFFIC_API_URL, params=page_params, timeout=120
                )
                response.raise_for_status()
                page: Any = response.json()
                if not isinstance(page, list):
                    raise ValueError("Chicago Data Portal returned an unexpected response")
                if not page:
                    break
                writer.writerows(page)
                rows_written += len(page)
                offset += len(page)
                print(f"Downloaded {rows_written:,} traffic exposure rows", flush=True)
                if len(page) < page_size:
                    break

    return rows_written


def _point_in_ring(longitude: float, latitude: float, ring: list[list[float]]) -> bool:
    inside = False
    previous = ring[-1]
    for current in ring:
        x1, y1 = previous[0], previous[1]
        x2, y2 = current[0], current[1]
        if (y1 > latitude) != (y2 > latitude):
            crossing_longitude = (x2 - x1) * (latitude - y1) / (y2 - y1) + x1
            if longitude < crossing_longitude:
                inside = not inside
        previous = current
    return inside


def _build_spatial_index(boundaries: list[dict[str, Any]]) -> dict:
    index: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for row in boundaries:
        geometry = row["the_geom"]
        geometry_type = geometry.get("type")
        coordinates = geometry.get("coordinates")
        if geometry_type == "Polygon":
            polygons = [coordinates]
        elif geometry_type == "MultiPolygon":
            polygons = coordinates
        else:
            raise ValueError(f"Unsupported boundary geometry: {geometry_type}")

        area_id = str(int(float(row["area_numbe"])))
        area_name = str(row["community"]).strip()
        for polygon in polygons:
            if not polygon or not polygon[0]:
                continue
            exterior = polygon[0]
            longitudes = [point[0] for point in exterior]
            latitudes = [point[1] for point in exterior]
            item = {
                "area_id": area_id,
                "area_name": area_name,
                "polygon": polygon,
                "min_lon": min(longitudes),
                "max_lon": max(longitudes),
                "min_lat": min(latitudes),
                "max_lat": max(latitudes),
            }
            lat_bins = range(
                math.floor(item["min_lat"] / GRID_SIZE),
                math.floor(item["max_lat"] / GRID_SIZE) + 1,
            )
            lon_bins = range(
                math.floor(item["min_lon"] / GRID_SIZE),
                math.floor(item["max_lon"] / GRID_SIZE) + 1,
            )
            for lat_bin in lat_bins:
                for lon_bin in lon_bins:
                    index.setdefault((lat_bin, lon_bin), []).append(item)
    if not index:
        raise ValueError("Community boundary data contains no usable polygons")
    return index


def _find_community_area(
    longitude: float, latitude: float, spatial_index: dict
) -> tuple[str, str] | None:
    if not math.isfinite(longitude) or not math.isfinite(latitude):
        return None
    candidates = spatial_index.get(
        (math.floor(latitude / GRID_SIZE), math.floor(longitude / GRID_SIZE)), ()
    )
    for item in candidates:
        if not (
            item["min_lon"] <= longitude <= item["max_lon"]
            and item["min_lat"] <= latitude <= item["max_lat"]
        ):
            continue
        polygon = item["polygon"]
        if not _point_in_ring(longitude, latitude, polygon[0]):
            continue
        if any(_point_in_ring(longitude, latitude, hole) for hole in polygon[1:]):
            continue
        return item["area_id"], item["area_name"]
    return None


def _map_coordinates(
    latitudes: pd.Series, longitudes: pd.Series, spatial_index: dict
) -> list[tuple[str, str] | None]:
    cache: dict[tuple[float, float], tuple[str, str] | None] = {}
    missing = object()
    mapped: list[tuple[str, str] | None] = []
    for latitude, longitude in zip(latitudes, longitudes, strict=True):
        if pd.isna(latitude) or pd.isna(longitude):
            mapped.append(None)
            continue
        key = (float(longitude), float(latitude))
        value = cache.get(key, missing)
        if value is missing:
            value = _find_community_area(key[0], key[1], spatial_index)
            cache[key] = value
        mapped.append(value)
    return mapped


def _segment_length_km(traffic: pd.DataFrame) -> pd.Series:
    lat1 = np.radians(pd.to_numeric(traffic["startlat"], errors="coerce"))
    lon1 = np.radians(pd.to_numeric(traffic["startlon"], errors="coerce"))
    lat2 = np.radians(pd.to_numeric(traffic["endlat"], errors="coerce"))
    lon2 = np.radians(pd.to_numeric(traffic["endlon"], errors="coerce"))
    delta_lat = lat2 - lat1
    delta_lon = lon2 - lon1
    haversine = (
        np.sin(delta_lat / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin(delta_lon / 2) ** 2
    )
    haversine = np.clip(haversine, 0.0, 1.0)
    return pd.Series(
        2 * 6371.0088 * np.arctan2(np.sqrt(haversine), np.sqrt(1 - haversine)),
        index=traffic.index,
    )


def prepare_daily_panel(
    crashes_path: Path, traffic_path: Path, boundaries_path: Path
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Aggregate crashes and observed vehicle-kilometers by community area and day."""
    with boundaries_path.open(encoding="utf-8") as boundary_file:
        boundaries: Any = json.load(boundary_file)
    if not isinstance(boundaries, list) or not boundaries:
        raise ValueError("Community boundary file must contain a non-empty JSON list")
    spatial_index = _build_spatial_index(boundaries)
    area_names = {
        str(int(float(row["area_numbe"]))): str(row["community"]).strip()
        for row in boundaries
    }

    traffic = pd.read_csv(traffic_path, low_memory=False)
    required_traffic = {
        "timestamp",
        "segmentid",
        "vehiclecount",
        "midpointlat",
        "midpointlon",
        "startlat",
        "startlon",
        "endlat",
        "endlon",
    }
    missing = sorted(required_traffic.difference(traffic.columns))
    if missing:
        raise ValueError(
            f"Traffic exposure CSV is missing required columns: {', '.join(missing)}"
        )
    traffic["date"] = pd.to_datetime(traffic["timestamp"], errors="coerce").dt.normalize()
    traffic_dates = traffic["date"].dropna()
    if traffic_dates.empty:
        raise ValueError("Traffic exposure CSV contains no valid dates")

    crashes = pd.read_csv(
        crashes_path,
        usecols=["crash_record_id", "crash_date", "latitude", "longitude"],
        low_memory=False,
    ).drop_duplicates("crash_record_id")
    crash_dates = pd.to_datetime(
        crashes["crash_date"].astype("string").str.slice(0, 10),
        format="%Y-%m-%d",
        errors="coerce",
    )
    in_traffic_period = crash_dates.between(traffic_dates.min(), traffic_dates.max())
    crashes = crashes.loc[in_traffic_period].copy()
    crash_dates = crash_dates.loc[in_traffic_period]
    crash_latitudes = pd.to_numeric(crashes["latitude"], errors="coerce")
    crash_longitudes = pd.to_numeric(crashes["longitude"], errors="coerce")
    crash_areas = _map_coordinates(crash_latitudes, crash_longitudes, spatial_index)
    crashes["date"] = crash_dates
    crashes["community_area_id"] = [
        area[0] if area is not None else None for area in crash_areas
    ]
    mapped_crashes = crashes.loc[
        crashes["date"].notna() & crashes["community_area_id"].notna(),
        ["date", "community_area_id"],
    ]
    crash_counts = (
        mapped_crashes.groupby(["date", "community_area_id"], as_index=False)
        .size()
        .rename(columns={"size": "crashes"})
    )

    traffic["vehiclecount"] = pd.to_numeric(traffic["vehiclecount"], errors="coerce")
    traffic["midpointlat"] = pd.to_numeric(traffic["midpointlat"], errors="coerce")
    traffic["midpointlon"] = pd.to_numeric(traffic["midpointlon"], errors="coerce")
    traffic_areas = _map_coordinates(
        traffic["midpointlat"], traffic["midpointlon"], spatial_index
    )
    traffic["community_area_id"] = [
        area[0] if area is not None else None for area in traffic_areas
    ]
    traffic["segment_length_km"] = _segment_length_km(traffic)
    traffic["exposure_vehicle_km"] = (
        traffic["vehiclecount"] * traffic["segment_length_km"]
    )
    valid_traffic = (
        traffic["date"].notna()
        & traffic["community_area_id"].notna()
        & traffic["exposure_vehicle_km"].gt(0)
        & np.isfinite(traffic["exposure_vehicle_km"])
    )
    traffic = traffic.loc[valid_traffic]
    if traffic.empty:
        raise ValueError(
            "No valid monitored traffic segments could be mapped to community areas"
        )
    exposure = (
        traffic.groupby(["date", "community_area_id"], as_index=False)
        .agg(
            exposure_vehicle_km=("exposure_vehicle_km", "sum"),
            monitored_segments=("segmentid", "nunique"),
        )
    )

    matched_crashes = crash_counts.merge(
        exposure[["date", "community_area_id"]],
        on=["date", "community_area_id"],
        how="inner",
    )
    modeled_crashes = int(matched_crashes["crashes"].sum())
    valid_mapped_crashes = int(mapped_crashes.shape[0])
    panel = exposure.merge(
        crash_counts, on=["date", "community_area_id"], how="left"
    )
    panel["crashes"] = panel["crashes"].fillna(0).astype(int)
    panel["community_area"] = panel["community_area_id"].map(area_names)
    panel = panel.sort_values(["date", "community_area_id"]).reset_index(drop=True)
    quality = {
        "crash_records_with_valid_dates_in_traffic_period": int(in_traffic_period.sum()),
        "crash_records_mapped_to_community_areas": valid_mapped_crashes,
        "crash_records_in_model_panel": modeled_crashes,
        "crash_records_without_same_day_exposure": max(
            0, valid_mapped_crashes - modeled_crashes
        ),
        "community_area_days": len(panel),
    }
    return panel, quality


def _make_features(panel: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    dates = pd.to_datetime(panel["date"])
    return pd.DataFrame(
        {
            "community_area_id": panel["community_area_id"].astype(str),
            "day_of_week": dates.dt.day_of_week.astype(str),
            "month": dates.dt.month.astype(str),
            "trend_years": (dates - origin).dt.days / 365.25,
        },
        index=panel.index,
    )


def train_daily_risk(
    crashes_path: Path,
    traffic_path: Path,
    boundaries_path: Path,
    output_dir: Path,
    forecast_days: int = 30,
) -> dict:
    """Fit an exposure-weighted daily count model and forecast by community area."""
    if forecast_days < 1 or forecast_days > 365:
        raise ValueError("forecast_days must be between 1 and 365")

    panel, quality = prepare_daily_panel(crashes_path, traffic_path, boundaries_path)
    unique_dates = pd.DatetimeIndex(panel["date"].drop_duplicates().sort_values())
    if len(unique_dates) < 10:
        raise ValueError("At least 10 distinct exposure dates are required")
    split_index = int(len(unique_dates) * 0.8)
    split_index = min(max(split_index, 1), len(unique_dates) - 1)
    split_date = unique_dates[split_index]
    training = panel.loc[panel["date"] < split_date].copy()
    testing = panel.loc[panel["date"] >= split_date].copy()

    origin = pd.to_datetime(panel["date"].min())
    categorical = ["community_area_id", "day_of_week", "month"]
    preprocessing = ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
            ("trend", "passthrough", ["trend_years"]),
        ]
    )
    model = Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            ("poisson", PoissonRegressor(alpha=0.1, max_iter=1_000)),
        ]
    )
    x_train = _make_features(training, origin)
    training_exposure = training["exposure_vehicle_km"].to_numpy(dtype=float)
    y_train_rate = (
        training["crashes"].to_numpy(dtype=float)
        * EXPOSURE_SCALE
        / training_exposure
    )
    median_exposure = float(np.median(training_exposure))
    if not math.isfinite(median_exposure) or median_exposure <= 0:
        raise ValueError("Training data has no positive traffic exposure")
    model.fit(
        x_train,
        y_train_rate,
        poisson__sample_weight=training_exposure / median_exposure,
    )

    x_test = _make_features(testing, origin)
    predicted_rate = model.predict(x_test)
    observed_exposure = testing["exposure_vehicle_km"].to_numpy(dtype=float)
    predicted_crashes = predicted_rate * observed_exposure / EXPOSURE_SCALE
    observed_crashes = testing["crashes"].to_numpy(dtype=float)
    test_metrics = {
        "mean_absolute_error_crashes_per_area_day": float(
            mean_absolute_error(observed_crashes, predicted_crashes)
        ),
        "root_mean_squared_error_crashes_per_area_day": float(
            np.sqrt(mean_squared_error(observed_crashes, predicted_crashes))
        ),
        "mean_poisson_deviance": float(
            mean_poisson_deviance(observed_crashes, np.maximum(predicted_crashes, 1e-12))
        ),
        "observed_crashes": int(observed_crashes.sum()),
        "predicted_crashes": float(predicted_crashes.sum()),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    holdout = testing[
        ["date", "community_area_id", "community_area", "crashes", "exposure_vehicle_km"]
    ].copy()
    holdout["predicted_crashes_per_million_vehicle_km"] = predicted_rate
    holdout["predicted_crashes"] = predicted_crashes
    holdout["estimated_probability_at_least_one_crash"] = 1 - np.exp(
        -predicted_crashes
    )
    holdout.to_csv(output_dir / "risk_holdout_predictions.csv", index=False)

    latest_date = pd.to_datetime(panel["date"].max())
    recent_start = latest_date - pd.Timedelta(days=29)
    recent_exposure = panel.loc[panel["date"] >= recent_start]
    forecast_exposure = (
        recent_exposure.groupby(["community_area_id", "community_area"], as_index=False)[
            "exposure_vehicle_km"
        ]
        .mean()
        .rename(columns={"exposure_vehicle_km": "assumed_exposure_vehicle_km"})
    )
    forecast_dates = pd.date_range(
        latest_date + pd.Timedelta(days=1), periods=forecast_days, freq="D"
    )
    forecast = forecast_exposure.assign(_key=1).merge(
        pd.DataFrame({"date": forecast_dates, "_key": 1}), on="_key"
    )
    forecast = forecast.drop(columns="_key")
    forecast["exposure_vehicle_km"] = forecast["assumed_exposure_vehicle_km"]
    forecast_rate = model.predict(_make_features(forecast, origin))
    forecast["predicted_crashes"] = (
        forecast_rate
        * forecast["assumed_exposure_vehicle_km"].to_numpy(dtype=float)
        / EXPOSURE_SCALE
    )
    forecast["predicted_crashes_per_million_vehicle_km"] = forecast_rate
    forecast["estimated_probability_at_least_one_crash"] = 1 - np.exp(
        -forecast["predicted_crashes"]
    )
    forecast = forecast[
        [
            "date",
            "community_area_id",
            "community_area",
            "assumed_exposure_vehicle_km",
            "predicted_crashes_per_million_vehicle_km",
            "predicted_crashes",
            "estimated_probability_at_least_one_crash",
        ]
    ].sort_values(["date", "predicted_crashes"], ascending=[True, False])
    forecast.to_csv(output_dir / "risk_forecast.csv", index=False)
    joblib.dump(
        {
            "model": model,
            "training_origin": origin,
            "exposure_scale_vehicle_km": EXPOSURE_SCALE,
            "exposure_description": (
                "Chicago 30-day-average traffic counts multiplied by monitored "
                "segment length; partial road coverage"
            ),
        },
        output_dir / "daily_neighborhood_risk.joblib",
    )

    report = {
        "model": "exposure-weighted Poisson regression",
        "target": "daily reported crash count by Chicago community area",
        "exposure_unit": "observed monitored-segment vehicle-kilometers per day",
        "exposure_source": (
            "Chicago Average Daily Traffic Counts (30-day rolling averages)"
        ),
        "coverage_warning": (
            "Traffic counts cover monitored road segments only. These estimates are "
            "a partial-coverage proxy, not citywide exposure-adjusted crash rates."
        ),
        "forecast_assumption": (
            "For future dates, each area's mean observed exposure over the latest "
            "30 calendar days is held constant."
        ),
        "crash_data_quality": quality,
        "panel": {
            "start_date": pd.to_datetime(panel["date"].min()).date().isoformat(),
            "end_date": latest_date.date().isoformat(),
            "community_area_days": len(panel),
            "areas": int(panel["community_area_id"].nunique()),
        },
        "training_period": {
            "start_date": pd.to_datetime(training["date"].min()).date().isoformat(),
            "end_date": pd.to_datetime(training["date"].max()).date().isoformat(),
            "area_days": len(training),
        },
        "test_period": {
            "start_date": pd.to_datetime(testing["date"].min()).date().isoformat(),
            "end_date": pd.to_datetime(testing["date"].max()).date().isoformat(),
            "area_days": len(testing),
        },
        "test_metrics": test_metrics,
        "forecast": {
            "start_date": forecast_dates.min().date().isoformat(),
            "end_date": forecast_dates.max().date().isoformat(),
            "days": forecast_days,
            "area_days": len(forecast),
        },
    }
    with (output_dir / "risk_metrics.json").open("w", encoding="utf-8") as report_file:
        json.dump(report, report_file, indent=2)
        report_file.write("\n")
    return report
