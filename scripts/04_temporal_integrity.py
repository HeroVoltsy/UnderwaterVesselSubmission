
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, date
import json

import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "acoustics"
OUT_DIR = ROOT / "outputs" / "temporal"

BATCH_SIZE = 100_000
OUT_DIR.mkdir(parents=True, exist_ok=True)


def parse_timestamp(value):
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    return datetime.fromisoformat(str(value))


def parse_file_date(value):
    if value is None:
        return None

    if isinstance(value, date):
        return value

    return datetime.strptime(str(value), "%Y%m%d").date()


def json_safe(value):
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return value


def main():
    report = {
        "files": {},
        "global": {
            "rows_scanned": 0,
            "null_timestamps": 0,
            "null_durations": 0,
            "file_date_timestamp_mismatches": 0,
        },
        "recorder_temporal_profiles": {},
    }

    # State persists across batches and files for each recorder.
    previous_timestamp = {}
    recorder_stats = defaultdict(lambda: {
        "rows": 0,
        "negative_intervals": 0,
        "zero_intervals": 0,
        "positive_intervals": 0,
        "interval_min_seconds": None,
        "interval_max_seconds": None,
        "interval_histogram": Counter(),
        "gaps_over_90s": 0,
        "gaps_over_300s": 0,
        "gaps_over_900s": 0,
        "duration_min_seconds": None,
        "duration_max_seconds": None,
        "duration_histogram": Counter(),
        "file_date_mismatches": 0,
        "chronological_order_violations": 0,
    })

    for parquet_path in sorted(DATA_DIR.glob("*.parquet")):
        pf = pq.ParquetFile(parquet_path)

        file_stats = {
            "rows": 0,
            "null_timestamps": 0,
            "null_durations": 0,
            "file_date_timestamp_mismatches": 0,
            "negative_intervals": 0,
            "zero_intervals": 0,
            "positive_intervals": 0,
            "gaps_over_90s": 0,
            "gaps_over_300s": 0,
            "gaps_over_900s": 0,
        }

        for batch in pf.iter_batches(
            batch_size=BATCH_SIZE,
            columns=["site", "recorder", "file_date", "t", "dur"],
        ):
            data = batch.to_pydict()

            for site, recorder, raw_date, raw_t, duration in zip(
                data["site"],
                data["recorder"],
                data["file_date"],
                data["t"],
                data["dur"],
            ):
                key = (str(site), str(recorder))
                stats = recorder_stats[key]

                file_stats["rows"] += 1
                stats["rows"] += 1
                report["global"]["rows_scanned"] += 1

                if raw_t is None:
                    file_stats["null_timestamps"] += 1
                    report["global"]["null_timestamps"] += 1
                    continue

                timestamp = parse_timestamp(raw_t)
                recording_date = parse_file_date(raw_date)

                if (
                    recording_date is not None
                    and timestamp.date() != recording_date
                ):
                    file_stats["file_date_timestamp_mismatches"] += 1
                    stats["file_date_mismatches"] += 1
                    report["global"][
                        "file_date_timestamp_mismatches"
                    ] += 1

                if duration is None:
                    file_stats["null_durations"] += 1
                    report["global"]["null_durations"] += 1
                else:
                    duration = float(duration)
                    stats["duration_histogram"][str(duration)] += 1

                    if stats["duration_min_seconds"] is None:
                        stats["duration_min_seconds"] = duration
                        stats["duration_max_seconds"] = duration
                    else:
                        stats["duration_min_seconds"] = min(
                            stats["duration_min_seconds"], duration
                        )
                        stats["duration_max_seconds"] = max(
                            stats["duration_max_seconds"], duration
                        )

                previous = previous_timestamp.get(key)

                if previous is not None:
                    delta = (timestamp - previous).total_seconds()

                    if delta < 0:
                        stats["negative_intervals"] += 1
                        file_stats["negative_intervals"] += 1
                        stats["chronological_order_violations"] += 1

                    elif delta == 0:
                        stats["zero_intervals"] += 1
                        file_stats["zero_intervals"] += 1

                    else:
                        stats["positive_intervals"] += 1
                        file_stats["positive_intervals"] += 1

                    stats["interval_histogram"][str(delta)] += 1

                    if stats["interval_min_seconds"] is None:
                        stats["interval_min_seconds"] = delta
                        stats["interval_max_seconds"] = delta
                    else:
                        stats["interval_min_seconds"] = min(
                            stats["interval_min_seconds"], delta
                        )
                        stats["interval_max_seconds"] = max(
                            stats["interval_max_seconds"], delta
                        )

                    if delta > 90:
                        stats["gaps_over_90s"] += 1
                        file_stats["gaps_over_90s"] += 1

                    if delta > 300:
                        stats["gaps_over_300s"] += 1
                        file_stats["gaps_over_300s"] += 1

                    if delta > 900:
                        stats["gaps_over_900s"] += 1
                        file_stats["gaps_over_900s"] += 1

                previous_timestamp[key] = timestamp

        report["files"][parquet_path.name] = file_stats

    for key, stats in recorder_stats.items():
        histogram = stats["interval_histogram"]
        duration_histogram = stats["duration_histogram"]

        report["recorder_temporal_profiles"][
            f"{key[0]} | {key[1]}"
        ] = {
            "rows": stats["rows"],
            "intervals": {
                "negative": stats["negative_intervals"],
                "zero": stats["zero_intervals"],
                "positive": stats["positive_intervals"],
                "minimum_seconds": stats["interval_min_seconds"],
                "maximum_seconds": stats["interval_max_seconds"],
                "most_common": histogram.most_common(15),
                "gaps_over_90s": stats["gaps_over_90s"],
                "gaps_over_300s": stats["gaps_over_300s"],
                "gaps_over_900s": stats["gaps_over_900s"],
            },
            "duration": {
                "minimum_seconds": stats["duration_min_seconds"],
                "maximum_seconds": stats["duration_max_seconds"],
                "most_common": duration_histogram.most_common(15),
            },
            "file_date_mismatches": stats["file_date_mismatches"],
            "chronological_order_violations": (
                stats["chronological_order_violations"]
            ),
        }

    output_path = OUT_DIR / "temporal_integrity.json"

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=json_safe)

    print("=" * 65)
    print("VESSEL TEMPORAL INTEGRITY")
    print("=" * 65)

    print("\nGlobal:")
    for key, value in report["global"].items():
        print(f"  {key}: {value:,}")

    print("\nRecorder summaries:")
    for recorder, profile in report["recorder_temporal_profiles"].items():
        intervals = profile["intervals"]
        duration = profile["duration"]

        print(f"\n  {recorder}")
        print(f"    Rows: {profile['rows']:,}")
        print(
            "    Intervals (negative / zero / positive): "
            f"{intervals['negative']:,} / "
            f"{intervals['zero']:,} / "
            f"{intervals['positive']:,}"
        )
        print(
            "    Interval range: "
            f"{intervals['minimum_seconds']} to "
            f"{intervals['maximum_seconds']} seconds"
        )
        print(
            "    Gaps >90s / >300s / >900s: "
            f"{intervals['gaps_over_90s']:,} / "
            f"{intervals['gaps_over_300s']:,} / "
            f"{intervals['gaps_over_900s']:,}"
        )
        print(
            "    Duration range: "
            f"{duration['minimum_seconds']} to "
            f"{duration['maximum_seconds']} seconds"
        )
        print(
            f"    Date mismatches: {profile['file_date_mismatches']:,}"
        )

    print(f"\nOutput: {output_path}")
    print("TEMPORAL INTEGRITY VALIDATION COMPLETE")


if __name__ == "__main__":
    main()
