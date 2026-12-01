"""Command-line entry point for the Chicago CrashLens pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

from crashlens.data import download_crashes, prepare_crashes
from crashlens.modeling import train_and_evaluate
from crashlens.risk import download_traffic_exposure, train_daily_risk


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m crashlens")
    commands = parser.add_subparsers(dest="command", required=True)

    download = commands.add_parser("download", help="download crashes, vehicles and people from Socrata")
    download.add_argument("--start-date", default="2018-01-01")
    download.add_argument("--end-date", help="exclusive end date, YYYY-MM-DD")
    download.add_argument("--page-size", type=int, default=50_000)
    download.add_argument("--output", type=Path, default=Path("data/raw/crashes.csv"))

    download.add_argument("--related-only", action="store_true", help="download People and Vehicles using the existing crash snapshot dates")
    download.add_argument("--crashes-only", action="store_true", help="download only Crashes")

    prepare = commands.add_parser("prepare", help="create the crash-level modeling table")
    prepare.add_argument("--input", type=Path, default=Path("data/raw/crashes.csv"))
    prepare.add_argument(
        "--output", type=Path, default=Path("data/processed/crashes_model.csv")
    )

    train = commands.add_parser("train", help="train and compare baseline classifiers")
    train.add_argument(
        "--input", type=Path, default=Path("data/processed/crashes_model.csv")
    )
    train.add_argument("--output-dir", type=Path, default=Path("outputs"))
    train.add_argument(
        "--max-train-rows",
        type=int,
        default=100_000,
        help="stratified training sample cap; use 0 to train on all rows",
    )

    exposure = commands.add_parser(
        "download-exposure",
        help="download monitored traffic counts and community-area boundaries",
    )
    exposure.add_argument("--start-date", default="2022-07-28")
    exposure.add_argument("--end-date", help="exclusive end date, YYYY-MM-DD")
    exposure.add_argument("--page-size", type=int, default=50_000)
    exposure.add_argument(
        "--output", type=Path, default=Path("data/raw/traffic_counts.csv")
    )
    exposure.add_argument(
        "--boundaries-output",
        type=Path,
        default=Path("data/raw/community_areas.json"),
    )

    risk = commands.add_parser(
        "risk",
        help="train daily community-area crash-rate model and forecast risk",
    )
    risk.add_argument(
        "--crashes", type=Path, default=Path("data/raw/crashes.csv")
    )
    risk.add_argument(
        "--traffic", type=Path, default=Path("data/raw/traffic_counts.csv")
    )
    risk.add_argument(
        "--boundaries",
        type=Path,
        default=Path("data/raw/community_areas.json"),
    )
    risk.add_argument("--output-dir", type=Path, default=Path("outputs/risk"))
    risk.add_argument("--forecast-days", type=int, default=30)

    analysis = commands.add_parser("analyze", help="generate descriptive tables and plots")
    analysis.add_argument("--input", type=Path, default=Path("data/processed/crashes_model.csv"))
    analysis.add_argument("--output-dir", type=Path, default=Path("outputs/eda"))
    analysis.add_argument("--min-group", type=int, default=100, help="minimum group size for summary tables")

    integrated = commands.add_parser("integrate", help="aggregate local people and vehicle CSVs for descriptive analysis")
    integrated.add_argument("--people", type=Path, default=Path("data/raw/people.csv"))
    integrated.add_argument("--vehicles", type=Path, default=Path("data/raw/vehicles.csv"))
    integrated.add_argument("--crashes", type=Path, default=Path("data/raw/crashes.csv"))
    integrated.add_argument("--output-dir", type=Path, default=Path("outputs/integrated"))

    args = parser.parse_args()
    if args.command == "download":
        from crashlens.download_related import download_related, snapshot_dates
        if args.related_only and args.crashes_only:
            parser.error("--related-only and --crashes-only cannot be combined")
        if not args.related_only:
            count = download_crashes(args.output, args.start_date, args.end_date, args.page_size)
            print(f"Saved {count:,} rows to {args.output}")
        if not args.crashes_only:
            start, end = snapshot_dates(args.output)
            download_related(args.output.parent, start, end, min(args.page_size, 10_000))
    elif args.command == "prepare":
        count = prepare_crashes(args.input, args.output)
        print(f"Prepared {count:,} crash rows at {args.output}")
    elif args.command == "train":
        report = train_and_evaluate(args.input, args.output_dir, args.max_train_rows)
        print(f"Saved metrics and models to {args.output_dir}")
        for model_name, scores in report["models"].items():
            print(
                f"{model_name}: ROC-AUC={scores['roc_auc']:.3f}, "
                f"average precision={scores['average_precision']:.3f}, "
                f"recall={scores['recall']:.3f}, precision={scores['precision']:.3f}"
            )
    elif args.command == "download-exposure":
        count = download_traffic_exposure(
            args.output,
            args.boundaries_output,
            args.start_date,
            args.end_date,
            args.page_size,
        )
        print(f"Saved {count:,} traffic exposure rows to {args.output}")
        print(f"Saved community boundaries to {args.boundaries_output}")
    elif args.command == "analyze":
        from crashlens.analysis import analyze
        summary = analyze(args.input, args.output_dir, args.min_group)
        print(f"Analyzed {summary['rows']:,} crashes, Saved descriptive tables and plots to {args.output_dir}")
    elif args.command == "integrate":
        from crashlens.integrated import integrate
        quality = integrate(args.crashes, args.vehicles, args.people, args.output_dir)
        print(f"Integrated descriptive counts for {quality['crashes']:,} crashes")
    else:
        report = train_daily_risk(
            args.crashes,
            args.traffic,
            args.boundaries,
            args.output_dir,
            args.forecast_days,
        )
        print(f"Saved daily risk estimates and model to {args.output_dir}")
        print(
            f"Holdout MAE={report['test_metrics']['mean_absolute_error_crashes_per_area_day']:.3f} "
            f"crashes per community-area day"
        )
        print(
            f"Forecast: {report['forecast']['start_date']} to "
            f"{report['forecast']['end_date']} across "
            f"{report['panel']['areas']} observed community areas"
        )


if __name__ == "__main__":
    main()
