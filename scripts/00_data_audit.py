from pathlib import Path
import json
import re
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq
import pyarrow.compute as pc


ROOT = Path(__file__).resolve().parents[1]
ACOUSTICS = ROOT / "data" / "acoustics"
TEST = ROOT / "Test.csv"
SUBMISSION = ROOT / "sample_submission.csv"

BATCH_SIZE = 100_000
BAND_PATTERN = re.compile(r"^TOL_", re.IGNORECASE)
TEST_PATTERN = re.compile(r"^m(\d+)_TOL_([0-9.]+)$")

report = {
    "parquet_files": {},
    "test": {},
    "submission": {}
}


def inspect_parquet(path):
    parquet = pq.ParquetFile(path)
    schema = parquet.schema_arrow

    result = {
        "rows": parquet.metadata.num_rows,
        "columns": parquet.metadata.num_columns,
        "schema": {},
        "band_columns": [],
        "quality_candidates": [],
        "null_counts": {},
        "nonfinite_counts": {}
    }

    for field in schema:
        result["schema"][field.name] = str(field.type)

        if BAND_PATTERN.match(field.name):
            result["band_columns"].append(field.name)

        if any(term in field.name.lower() for term in
               ["quality", "valid", "flag", "status"]):
            result["quality_candidates"].append(field.name)

        result["null_counts"][field.name] = 0
        result["nonfinite_counts"][field.name] = 0

    for batch in parquet.iter_batches(batch_size=BATCH_SIZE):
        for field in schema:
            name = field.name
            values = batch.column(schema.get_field_index(name))

            result["null_counts"][name] += values.null_count

            if pa.types.is_floating(field.type):
                nan_count = pa.compute.sum(
                    pc.cast(
                        pc.is_nan(values),
                        pa.int64()
                    )
                ).as_py()

                result["nonfinite_counts"][name] += (
                    nan_count or 0
                )

    result["missing_percent"] = {
        name: round(count / result["rows"] * 100, 4)
        for name, count in result["null_counts"].items()
    }

    return result


print("\n" + "=" * 65)
print("SOUTH AFRICAN ACOUSTIC DATA AUDIT")
print("=" * 65)

for path in sorted(ACOUSTICS.glob("*.parquet")):
    print(f"\nInspecting {path.name}...")

    result = inspect_parquet(path)
    report["parquet_files"][path.name] = result

    print(f"Rows: {result['rows']:,}")
    print(f"Columns: {result['columns']}")
    print(f"Frequency bands: {len(result['band_columns'])}")
    print(f"Quality candidates: {result['quality_candidates']}")

    missing = {
        k: v for k, v in result["missing_percent"].items()
        if v > 0
    }

    if missing:
        print("Columns with missing values:", missing)


print("\n" + "=" * 65)
print("TEST DATA AUDIT")
print("=" * 65)

test_table = pacsv.read_csv(
    TEST,
    read_options=pacsv.ReadOptions(block_size=1 << 20)
)

test_columns = test_table.column_names
feature_columns = [
    col for col in test_columns if col != "ID"
]

parsed_features = []

for col in feature_columns:
    match = TEST_PATTERN.match(col)

    if match:
        parsed_features.append({
            "column": col,
            "minute": int(match.group(1)),
            "frequency": float(match.group(2))
        })

minutes = sorted(set(x["minute"] for x in parsed_features))
frequencies = sorted(set(x["frequency"] for x in parsed_features))

test_ids = test_table.column("ID").to_pylist()

test_nulls = {
    col: test_table.column(col).null_count
    for col in feature_columns
}

report["test"] = {
    "rows": test_table.num_rows,
    "columns": len(test_columns),
    "feature_count": len(feature_columns),
    "parsed_feature_count": len(parsed_features),
    "minutes": minutes,
    "frequency_centres": frequencies,
    "unique_ids": len(set(test_ids)),
    "duplicate_ids": len(test_ids) - len(set(test_ids)),
    "null_cells": sum(test_nulls.values()),
    "null_percent": round(
        100 * sum(test_nulls.values()) /
        max(1, test_table.num_rows * len(feature_columns)),
        4
    ),
    "columns_not_matching_expected_pattern": [
        col for col in feature_columns
        if not TEST_PATTERN.match(col)
    ]
}

print(f"Shape: {test_table.num_rows:,} × {len(test_columns)}")
print(f"Acoustic features: {len(feature_columns)}")
print(f"Parsed features: {len(parsed_features)}")
print(f"Minutes: {minutes}")
print(f"Frequency bands: {len(frequencies)}")
print(f"Unique IDs: {report['test']['unique_ids']:,}")
print(f"Duplicate IDs: {report['test']['duplicate_ids']}")
print(f"Missing cells: {report['test']['null_cells']:,}")
print(f"Missing percentage: {report['test']['null_percent']}%")

if SUBMISSION.exists():
    submission = pacsv.read_csv(SUBMISSION)

    submission_ids = submission.column("ID").to_pylist()

    report["submission"] = {
        "rows": submission.num_rows,
        "columns": submission.column_names,
        "unique_ids": len(set(submission_ids)),
        "duplicate_ids": len(submission_ids) - len(set(submission_ids)),
        "missing_test_ids": len(set(test_ids) - set(submission_ids)),
        "extra_ids": len(set(submission_ids) - set(test_ids))
    }

    print("\nSubmission compatibility:")
    print(report["submission"])

output_dir = ROOT / "outputs" / "audit"
output_dir.mkdir(parents=True, exist_ok=True)

output_file = output_dir / "data_audit.json"

with open(output_file, "w") as f:
    json.dump(report, f, indent=2, default=str)

print("\n" + "=" * 65)
print(f"Audit saved: {output_file}")
print("AUDIT COMPLETE")
print("=" * 65)
