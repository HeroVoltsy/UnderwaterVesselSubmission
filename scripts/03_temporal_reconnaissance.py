
from pathlib import Path
from collections import Counter, defaultdict
import json

import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "acoustics"
RECORDER_CSV = ROOT / "data" / "recorders.csv"
OUT_DIR = ROOT / "outputs" / "temporal"

BATCH_SIZE = 100_000
TEMPORAL_FIELDS = ["file_date", "t", "dur"]
IDENTITY_FIELDS = ["site", "recorder"]

OUT_DIR.mkdir(parents=True, exist_ok=True)


def json_value(value):
    if value is None:
        return None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def main():
    import csv

    report = {
        "batch_size": BATCH_SIZE,
        "files": {},
        "observed_recorder_counts": {},
        "field_profiles": {},
    }

    observed_counts = Counter()
    field_profiles = defaultdict(
        lambda: {
            "nulls": 0,
            "non_nulls": 0,
            "examples": [],
            "minimum": None,
            "maximum": None,
        }
    )

    for parquet_path in sorted(DATA_DIR.glob("*.parquet")):
        pf = pq.ParquetFile(parquet_path)
        file_report = {
            "rows": pf.metadata.num_rows,
            "schema": {},
            "rows_scanned": 0,
        }

        for field in pf.schema_arrow:
            file_report["schema"][field.name] = str(field.type)

        for batch in pf.iter_batches(
            batch_size=BATCH_SIZE,
            columns=IDENTITY_FIELDS + TEMPORAL_FIELDS,
        ):
            data = batch.to_pydict()
            n = batch.num_rows
            file_report["rows_scanned"] += n

            for site, recorder in zip(
                data["site"], data["recorder"]
            ):
                observed_counts[
                    (json_value(site), json_value(recorder))
                ] += 1

            for field in TEMPORAL_FIELDS:
                profile = field_profiles[field]
                values = data[field]

                for value in values:
                    if value is None:
                        profile["nulls"] += 1
                        continue

                    profile["non_nulls"] += 1

                    if len(profile["examples"]) < 12:
                        example = json_value(value)
                        if example not in profile["examples"]:
                            profile["examples"].append(example)

                    # Only compute extrema for mutually comparable values.
                    if isinstance(value, (int, float)):
                        if profile["minimum"] is None:
                            profile["minimum"] = value
                            profile["maximum"] = value
                        else:
                            profile["minimum"] = min(
                                profile["minimum"], value
                            )
                            profile["maximum"] = max(
                                profile["maximum"], value
                            )

        report["files"][parquet_path.name] = file_report

    report["observed_recorder_counts"] = {
        f"{site} | {recorder}": count
        for (site, recorder), count in sorted(
            observed_counts.items()
        )
    }

    report["field_profiles"] = dict(field_profiles)

    # Read declared recorder counts for comparison.
    declared = {}
    with open(RECORDER_CSV, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            key = (row["site"], row["recorder"])
            declared[key] = int(row["rows"])

    comparisons = []
    for key in sorted(set(declared) | set(observed_counts)):
        observed = observed_counts.get(key, 0)
        expected = declared.get(key)

        comparisons.append({
            "site": key[0],
            "recorder": key[1],
            "declared_rows": expected,
            "observed_rows": observed,
            "difference": (
                observed - expected if expected is not None else None
            ),
            "metadata_pair_found": key in declared,
        })

    report["recorder_row_comparison"] = comparisons
    report["recorder_pair_counts"] = {
        "declared_pairs": len(declared),
        "observed_pairs": len(observed_counts),
        "exact_pair_matches": sum(
            1 for item in comparisons
            if item["metadata_pair_found"]
            and item["difference"] == 0
        ),
        "mismatched_or_unmatched_pairs": [
            item for item in comparisons
            if not item["metadata_pair_found"]
            or item["difference"] != 0
        ],
    }

    output_path = OUT_DIR / "temporal_reconnaissance.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=json_value)

    print("=" * 65)
    print("VESSEL TEMPORAL RECONNAISSANCE")
    print("=" * 65)

    for field, profile in report["field_profiles"].items():
        print(f"\n{field}:")
        print(f"  Non-null: {profile['non_nulls']:,}")
        print(f"  Null:     {profile['nulls']:,}")
        print(f"  Examples: {profile['examples']}")
        print(
            f"  Numeric range: "
            f"{profile['minimum']} to {profile['maximum']}"
        )

    print("\nRecorder comparison:")
    print(
        "  Exact pair matches:",
        report["recorder_pair_counts"]["exact_pair_matches"],
    )
    print(
        "  Mismatched/unmatched pairs:",
        len(report["recorder_pair_counts"][
            "mismatched_or_unmatched_pairs"
        ]),
    )

    print(f"\nOutput: {output_path}")
    print("TEMPORAL RECONNAISSANCE COMPLETE")


if __name__ == "__main__":
    main()
