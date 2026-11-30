"""Integrate People and Vehicles datasets for descriptive analysis without target leakage."""
from pathlib import Path
import pandas as pd
import json
from crashlens.data import SOURCE_COLUMNS

def _counts(path, name):
    counts = pd.Series(dtype='int64')
    rows = missing = 0
    header = pd.read_csv(path, nrows=0).columns
    matches = [c for c in header if c.lower().strip() == 'crash_record_id']
    if len(matches) != 1:
        raise ValueError(f'{path}: expected a crash_record_id column')
    col = matches[0]
    for chunk in pd.read_csv(path, usecols=[col], dtype={col: 'string'}, chunksize=200000):
        ids = chunk[col].str.strip().replace('', pd.NA)
        rows += len(ids); missing += int(ids.isna().sum())
        counts = counts.add(ids.value_counts(), fill_value=0)
    return counts.astype('int64').rename(name), {'source_rows': rows, 'missing_ids': missing, 'unique_crash_ids': len(counts)}

def integrate(crashes, vehicles, people, output_dir):
    base = pd.read_csv(crashes, usecols=['crash_record_id', 'injuries_total', 'crash_date'], dtype={'crash_record_id': 'string'})
    base['crash_record_id'] = base.crash_record_id.str.strip().replace('', pd.NA)
    target = pd.to_numeric(base.injuries_total, errors='coerce')
    valid = target.ge(0) & target.mod(1).eq(0) & base.crash_record_id.notna() & pd.to_datetime(base.crash_date, format='mixed', errors='coerce').notna()
    base = base.loc[valid].copy()
    base['injury_crash'] = target.loc[valid].gt(0).astype(int)
    base = base.drop_duplicates('crash_record_id').drop(columns=['injuries_total'])
    quality = {'crashes': len(base)}
    for path, name in [(vehicles, 'vehicle_records'), (people, 'person_records')]:
        counts, stats = _counts(path, name)
        counts.index.name = 'crash_record_id'
        base = base.merge(counts, left_on='crash_record_id', right_index=True, how='left', validate='one_to_one')
        stats['matched_crashes'] = int(base[name].notna().sum())
        quality[name] = stats
        base[name] = base[name].astype('Int64')
    output_dir.mkdir(parents=True, exist_ok=True)
    base.to_csv(output_dir / 'related_crash_counts.csv', index=False)
    for name in ['vehicle_records', 'person_records']:
        table = base.assign(record_count=base[name].astype('string').fillna('Unmatched')).groupby('record_count').injury_crash.agg(crashes='size', injury_crashes='sum').reset_index()
        table['injury_share'] = table.injury_crashes / table.crashes
        table.to_csv(output_dir / f'by_{name}.csv', index=False)
    (output_dir / 'related_quality.json').write_text(json.dumps(quality, indent=2), encoding='utf-8')
    return quality