"""Download and prepare crash-level data from the Chicago Data Portal."""

from __future__ import annotations

import csv
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import requests

DATASET_ID = "85ca-t3if"
API_URL = f"https://data.cityofchicago.org/resource/{DATASET_ID}.json"
PAGE_SIZE = 50_000

SOURCE_COLUMNS = [
    "crash_record_id",
    "crash_date",
    "posted_speed_limit",
    "weather_condition",
    "lighting_condition",
    "roadway_surface_cond",
    "intersection_related_i",
    "injuries_total",
    "latitude",
    "longitude",
]

CATEGORICAL_FEATURES = [
    "hour",
    "day_of_week",
    "month",
    "weather_condition",
    "lighting_condition",
    "roadway_surface_cond",
    "intersection_related_i",
    "location_cell",
]
NUMERIC_FEATURES = ["posted_speed_limit"]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES
TARGET_COLUMN = "injury_crash"


def download_crashes(
    output_path: Path,
    start_date: str,
    end_date: str | None = None,
    page_size: int = PAGE_SIZE,
) -> int:
    """Download selected crash fields in stable, offset-paginated API batches."""
    start = date.fromisoformat(start_date)
    if end_date and date.fromisoformat(end_date) <= start:
        raise ValueError("end_date must be later than start_date")
    if page_size < 1 or page_size > PAGE_SIZE:
        raise ValueError(f"page_size must be between 1 and {PAGE_SIZE}")

    where_parts = [f"crash_date >= '{start_date}T00:00:00'"]
    if end_date:
        where_parts.append(f"crash_date < '{end_date}T00:00:00'")
    params = {
        "$select": ",".join(SOURCE_COLUMNS),
        "$where": " AND ".join(where_parts),
        "$order": "crash_record_id",
        "$limit": page_size,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows_written = 0
    with output_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=SOURCE_COLUMNS)
        writer.writeheader()
        offset = 0
        with requests.Session() as session:
            while True:
                page_params = {**params, "$offset": offset}
                response = session.get(API_URL, params=page_params, timeout=120)
                response.raise_for_status()
                page: Any = response.json()
                if not isinstance(page, list):
                    raise ValueError("Chicago Data Portal returned an unexpected response")
                if not page:
                    break
                writer.writerows(page)
                rows_written += len(page)
                offset += len(page)
                print(f"Downloaded {rows_written:,} crash records", flush=True)
                if len(page) < page_size:
                    break

    return rows_written


def prepare_crashes(input_path: Path, output_path: Path) -> int:
    """Create one modeling row per crash and exclude outcome-derived fields."""
    data = pd.read_csv(input_path, low_memory=False)
    required = set(SOURCE_COLUMNS)
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {', '.join(missing)}")

    crash_date = pd.to_datetime(data["crash_date"], errors="coerce", utc=True)
    injuries_total = pd.to_numeric(data["injuries_total"], errors="coerce")
    valid_target = injuries_total.notna() & injuries_total.ge(0) & crash_date.notna()
    data = data.loc[valid_target].copy()
    crash_date = crash_date.loc[valid_target]
    injuries_total = injuries_total.loc[valid_target]

    prepared = pd.DataFrame(index=data.index)
    prepared["crash_date"] = crash_date
    prepared["hour"] = crash_date.dt.hour.astype("string")
    prepared["day_of_week"] = crash_date.dt.day_of_week.astype("string")
    prepared["month"] = crash_date.dt.month.astype("string")
    prepared["posted_speed_limit"] = pd.to_numeric(
        data["posted_speed_limit"], errors="coerce"
    )

    for column in (
        "weather_condition",
        "lighting_condition",
        "roadway_surface_cond",
        "intersection_related_i",
    ):
        prepared[column] = data[column].fillna("Unknown").astype("string").str.strip()
        prepared[column] = prepared[column].replace("", "Unknown")

    latitude = pd.to_numeric(data["latitude"], errors="coerce").round(2)
    longitude = pd.to_numeric(data["longitude"], errors="coerce").round(2)
    has_location = latitude.notna() & longitude.notna()
    prepared["location_cell"] = "Unknown"
    prepared.loc[has_location, "location_cell"] = (
        latitude.loc[has_location].astype(str)
        + "_"
        + longitude.loc[has_location].astype(str)
    )
    prepared[TARGET_COLUMN] = injuries_total.gt(0).astype("int8")

    prepared = prepared[["crash_date", *FEATURE_COLUMNS, TARGET_COLUMN]]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    prepared.to_csv(output_path, index=False)
    return len(prepared)
