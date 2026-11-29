from pathlib import Path
import json
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from crashlens.data import FEATURE_COLUMNS, TARGET_COLUMN

def grouped(data, cols):
    table = (data.groupby(cols, dropna=False, observed=True)[TARGET_COLUMN]
             .agg(crashes="size", injury_crashes="sum").reset_index())
    table["injury_share"] = table.injury_crashes / table.crashes
    return table

def analyze(input_path: Path, output_dir: Path, min_group: int = 100):
    if min_group < 1:
        raise ValueError("min_group must be positive")
    data = pd.read_csv(input_path, parse_dates=["crash_date"])
    if data.empty:
        raise ValueError("No prepared crash records")
    if not data[TARGET_COLUMN].isin([0, 1]).all():
        raise ValueError("Expected binary injury target")
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {"rows": len(data), "injury_crashes": int(data[TARGET_COLUMN].sum()),
               "injury_share": float(data[TARGET_COLUMN].mean()),
               "start": data.crash_date.min().isoformat(), "end": data.crash_date.max().isoformat(),
               "min_group": min_group,
               "unknown_or_missing": {c: int((data[c].isna() | data[c].astype(str).str.upper().eq("UNKNOWN")).sum()) for c in FEATURE_COLUMNS}}
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    data["year"] = data.crash_date.dt.year
    data["time_band"] = pd.cut(pd.to_numeric(data.hour), [-1, 5, 11, 17, 23],
                               labels=["00-05", "06-11", "12-17", "18-23"])
    for col in ["year", *FEATURE_COLUMNS]:
        grouped(data, [col]).to_csv(output_dir / f"by_{col}.csv", index=False)
    locations = grouped(data[data.location_cell.ne("Unknown") & data.location_cell.notna()], ["location_cell"])
    locations = locations.sort_values("crashes", ascending=False)
    locations.to_csv(output_dir / "location_counts.csv", index=False)
    locations[locations.crashes >= min_group].sort_values(["injury_share", "crashes"], ascending=False).to_csv(output_dir / "location_injury_share.csv", index=False)
    combos = grouped(data[data.location_cell.ne("Unknown") & data.location_cell.notna()], ["time_band", "weather_condition", "location_cell"])
    combos[combos.crashes >= min_group].sort_values(["injury_share", "crashes"], ascending=False).to_csv(output_dir / "time_weather_location.csv", index=False)

    for col, label in [("hour", "Hour of day"), ("weather_condition", "Weather"), ("year", "Calendar year")]:
        table = grouped(data, [col])
        if col == "weather_condition":
            table = table.sort_values("crashes", ascending=False).head(12)
        fig, axes = plt.subplots(2, 1, figsize=(10, 7), layout="constrained")
        x = range(len(table))
        axes[0].bar(x, table.crashes, color="#457B9D")
        axes[0].set_ylabel("Reported crashes")
        axes[1].bar(x, table.injury_share * 100, color="#E9C46A")
        axes[1].set_ylabel("Injury share (%)")
        axes[1].axhline(summary["injury_share"] * 100, linestyle="--", color="black", label="Overall share")
        axes[1].legend()
        for ax in axes:
            ax.set_xticks(list(x), table[col].astype(str), rotation=35 if col == "weather_condition" else 0, ha="right" if col == "weather_condition" else "center")
            ax.set_xlabel(label)
        fig.suptitle(f"Reported Chicago crashes by {label.lower()}")
        fig.savefig(output_dir / f"by_{col}.png", dpi=300)
        plt.close(fig)
    if not locations.empty:
        coords = locations.location_cell.str.extract(r"^(-?\d+(?:\.\d+)?)_(-?\d+(?:\.\d+)?)$").astype(float)
        cells = locations.assign(lat=coords[0], lon=coords[1]).dropna(subset=["lat", "lon"])
        if not cells.empty:
            fig, axes = plt.subplots(1, 2, figsize=(12, 6), layout="constrained")
            for ax, table, val, title in [(axes[0], cells, "crashes", "Crash counts"), (axes[1], cells[cells.crashes >= min_group], "injury_share", f"Injury share (n ≥ {min_group})")]:
                if not table.empty:
                    sc = ax.scatter(table.lon, table.lat, c=table[val] * (100 if val == "injury_share" else 1), cmap="plasma", s=18, marker="s")
                    fig.colorbar(sc, ax=ax, label="Injury share (%)" if val == "injury_share" else "Crashes")
                ax.set-title(title); ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude"); ax.set_aspect("equal")
            fig.suptitle("Reported Chicago crashes by location")
            fig.savefig(output_dir / "location_maps.png", dpi=300)
            plt.close(fig)
    return summary