"""Download and prepare crash-level data from the Chicago Data Portal."""

from __future__ import annotations

import csv
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import time
import json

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
    """Download crash records, resuming an existing partial file."""
    start = date.fromisoformat(start_date)

    if end_date and date.fromisoformat(end_date) <= start:
        raise ValueError("end_date must be later than start_date")

    if not 1 <= page_size <= PAGE_SIZE:
        raise ValueError(
            f"page_size must be between 1 and {PAGE_SIZE}"
        )

    where_parts = [
        f"crash_date >= '{start_date}T00:00:00'"
    ]

    if end_date:
        where_parts.append(
            f"crash_date < '{end_date}T00:00:00'"
        )

    params = {
        "$select": ",".join(SOURCE_COLUMNS),
        "$where": " AND ".join(where_parts),
        "$order": "crash_record_id",
        "$limit": page_size,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)

    partial_path = output_path.with_suffix(
        output_path.suffix + ".part"
    )

    rows_written = 0
    resume = partial_path.exists() and partial_path.stat().st_size > 0

    # Count previously downloaded rows before opening for append.
    if resume:
        with partial_path.open(
            "r", newline="", encoding="utf-8"
        ) as existing:
            reader = csv.DictReader(existing)

            if reader.fieldnames != SOURCE_COLUMNS:
                raise ValueError(
                    "Partial file has unexpected columns"
                )

            for row in reader:
                if None in row or any(
                    value is None for value in row.values()
                ):
                    raise ValueError(
                        "Partial file contains an incomplete row"
                    )

                rows_written += 1

        print(
            f"Resuming after {rows_written:,} records",
            flush=True
        )

    mode = "a" if resume else "w"
    offset = rows_written

    # Keep the file open throughout the entire download.
    with partial_path.open(
        mode, newline="", encoding="utf-8"
    ) as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=SOURCE_COLUMNS
        )

        if not resume:
            writer.writeheader()

        with requests.Session() as session:
            while True:
                page_params = {
                    **params,
                    "$offset": offset
                }

                # Retry the complete request, including response reading.
                for attempt in range(6):
                    try:
                        response = session.get(
                            API_URL,
                            params=page_params,
                            timeout=(20, 180)
                        )

                        response.raise_for_status()
                        page = response.json()

                        if not isinstance(page, list):
                            raise ValueError(
                                "Unexpected response: expected a list"
                            )

                        # Validate before writing any rows from this page.
                        if any(
                            not isinstance(row, dict)
                            or not row.get("crash_record_id")
                            or set(row) - set(SOURCE_COLUMNS)
                            for row in page
                        ):
                            raise ValueError(
                                "Response contains unexpected records"
                            )

                        break

                    except (
                        requests.exceptions.RequestException,
                        ValueError
                    ) as error:
                        if attempt == 5:
                            print(
                                "Download stopped. Saved records remain "
                                f"in {partial_path}",
                                flush=True
                            )
                            raise

                        delay = min(60, 2 ** (attempt + 1))

                        print(
                            f"Request failed: {error}\n"
                            f"Retrying in {delay} seconds...",
                            flush=True
                        )

                        time.sleep(delay)

                if not page:
                    break

                writer.writerows(page)
                output_file.flush()

                rows_written += len(page)
                offset += len(page)

                print(
                    f"Downloaded {rows_written:,} crash records",
                    flush=True
                )

                if len(page) < page_size:
                    break

    # Finalize only after the download finishes successfully.
    partial_path.replace(output_path)

    metadata = {
        "dataset_id": DATASET_ID,
        "url": API_URL,
        "downloaded_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "start_date": start_date,
        "exclusive_end_date": end_date,
        "rows": rows_written,
        "bytes": output_path.stat().st_size,
    }

    output_path.with_suffix(".source.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8"
    )

    print(
        f"Finished: saved {rows_written:,} crash records "
        f"to {output_path}",
        flush=True
    )

    return rows_written


def prepare_crashes(input_path: Path, output_path: Path) -> int:
    """Create one modeling row per crash and exclude outcome-derived fields."""
    data = pd.read_csv(input_path, low_memory=False)
    required = set(SOURCE_COLUMNS)
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {', '.join(missing)}")

    raw_rows = len(data)
    data["crash_record_id"] = data["crash_record_id"].astype("string").str.strip().replace("", pd.NA)
    crash_date = pd.to_datetime(data["crash_date"], errors="coerce", format="mixed")
    injuries_total = pd.to_numeric(data["injuries_total"], errors="coerce")
    valid_target = injuries_total.notna() & injuries_total.ge(0) & injuries_total.mod(1).eq(0) & crash_date.notna() & data["crash_record_id"].notna()
    data = data.loc[valid_target].copy()
    before_dedup = len(data)
    data = data.drop_duplicates("crash_record_id", keep="first")
    crash_date = crash_date.loc[data.index]
    injuries_total = injuries_total.loc[data.index]

    prepared = pd.DataFrame(index=data.index)
    prepared["crash_date"] = crash_date
    prepared["hour"] = crash_date.dt.hour.astype("string")
    prepared["day_of_week"] = crash_date.dt.day_of_week.astype("string")
    prepared["month"] = crash_date.dt.month.astype("string")
    prepared["posted_speed_limit"] = pd.to_numeric(
        data["posted_speed_limit"], errors="coerce"
    )

    prepared["posted_speed_limit"] = prepared["posted_speed_limit"].where(prepared["posted_speed_limit"].between(1, 100))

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
    has_location = latitude.between(41.60, 42.10) & longitude.between(-88.0, -87.40)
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
    quality = {
            "raw_rows": raw_rows, "prepared_rows": len(prepared),
            "invalid_id_date_or_target_rows": raw_rows - before_dedup,
            "duplicate_crash_ids_removed": before_dedup - len(prepared),
            "unknown_location_rows": int((prepared["location_cell"] == "Unknown").sum()),
            "missing_or_invalid_speed_rows": int(prepared["posted_speed_limit"].isna().sum()),
            "source_file_bytes": input_path.stat().st_size,
        }
    source_metadata = input_path.with_suffix(".source.json")
    if source_metadata.exists():
        quality["source_metadata"] = json.loads(source_metadata.read_text(encoding="utf-8"))
    output_path.with_suffix(".quality.json").write_text(json.dumps(quality, indent=2), encoding="utf-8")
    return len(prepared)
