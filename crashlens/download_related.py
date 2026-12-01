"""Download the related crash records needed for descriptive integration."""
from __future__ import annotations

import csv
import json
from datetime import date, datetime, timezone
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


def snapshot_dates(crashes: Path) -> tuple[str, str | None]:
    """Use the existing crash snapshot's recorded date filters."""
    if not crashes.is_file():
        raise FileNotFoundError(f"Missing crash snapshot: {crashes}")
    metadata = json.loads(crashes.with_suffix('.source.json').read_text(encoding='utf-8'))
    return metadata['start_date'], metadata['exclusive_end_date']


def download_related(output_dir: Path, start_date: str, end_date: str | None,
                     page_size: int = 10_000) -> None:
    start = date.fromisoformat(start_date)
    end = date.fromisoformat(end_date) if end_date else None
    if end and end <= start:
        raise ValueError('end_date must be later than start_date')
    if not 1 <= page_size <= 10_000:
        raise ValueError('page_size must be between 1 and 10000')
    output_dir.mkdir(parents=True, exist_ok=True)
    filters = [f"crash_date >= '{start.isoformat()}T00:00:00'"]
    if end:
        filters.append(f"crash_date < '{end.isoformat()}T00:00:00'")
    retry = Retry(total=5, backoff_factor=2, status_forcelist=(429, 500, 502, 503, 504),
                  allowed_methods=frozenset({'GET'}))
    with requests.Session() as session:
        session.mount('https://', HTTPAdapter(max_retries=retry))
        for name, dataset, key in [('vehicles', '68nd-jvt3', 'crash_unit_id'),
                                   ('people', 'u6pd-qa9d', 'person_id')]:
            path = output_dir / f'{name}.csv'
            partial = path.with_suffix('.csv.part')
            url = f'https://data.cityofchicago.org/resource/{dataset}.json'
            fields = [key, 'crash_record_id', 'crash_date']
            if name == "vehicles":
                fields += ["vehicle_year", "num_passengers", "vehicle_type", "make"]
            else: 
                fields += ["age", "person_type", "sex", "injury_classification"]
            last = None
            count = 0
            with partial.open('w', newline='', encoding='utf-8') as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                while True:
                    where = filters.copy()
                    if last is not None:
                        literal = str(int(last)) if key == 'crash_unit_id' else "'" + str(last).replace("'", "''") + "'"
                        where.append(f'{key} > {literal}')
                    params = {'$select': ','.join(fields), '$where': ' AND '.join(where),
                              '$order': key, '$limit': page_size}
                    response = session.get(url, params=params, timeout=(15, 180))
                    response.raise_for_status()
                    rows = response.json()
                    if not isinstance(rows, list):
                        raise ValueError(f'Unexpected response for {name}')
                    if not rows:
                        break
                    new_last = rows[-1][key]
                    if new_last == last:
                        raise ValueError(f'Pagination did not advance for {name}')
                    writer.writerows(rows)
                    count += len(rows)
                    last = new_last
                    print(f'Downloaded {count:,} {name} records', flush=True)
                    if len(rows) < page_size:
                        break
            partial.replace(path)
            path.with_suffix('.source.json').write_text(json.dumps({
                'dataset_id': dataset, 'url': url,
                'downloaded_at_utc': datetime.now(timezone.utc).isoformat(),
                'start_date': start_date, 'exclusive_end_date': end_date,
                'rows': count,
            }, indent=2), encoding='utf-8')
            print(f'Saved {count:,} rows to {path}', flush=True)
