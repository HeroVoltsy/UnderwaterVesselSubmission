
from pathlib import Path
import json
import re

import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.csv as pacsv
import pyarrow.compute as pc


ROOT = Path(__file__).resolve().parents[1]
ACOUSTICS = ROOT / "data" / "acoustics"
METADATA = ROOT / "data"
OUTPUT = ROOT / "outputs" / "schema"

BAND_PATTERN = re.compile(r"^TOL_(\d+(?:\.\d+)?)$", re.I)

OUTPUT.mkdir(parents=True, exist_ok=True)


def get_bands(schema):
    return {
        field.name: float(match.group(1))
        for field in schema
        if (match := BAND_PATTERN.match(field.name))
    }


def inspect_file(path):
    parquet = pq.ParquetFile(path)
    schema = parquet.schema_arrow
    bands = get_bands(schema)

    return {
        "file": path.name,
        "rows": parquet.metadata.num_rows,
        "columns": schema.names,
        "schema": {
            field.name: str(field.type)
            for field in schema
        },
        "bands": bands,
        "non_band_columns": [
            name for name in schema.names
            if name not in bands
        ]
    }


def inspect_metadata(path, key):
    table = pacsv.read_csv(path)

    return {
        "file": path.name,
        "rows": table.num_rows,
        "columns": table.column_names,
        "null_counts": {
            name: table.column(name).null_count
            for name in table.column_names
        },
        "unique_keys": (
            pc.count_distinct(table.column(key)).as_py()
            if key in table.column_names else None
        )
    }


files = sorted(ACOUSTICS.glob("*.parquet"))

if not files:
    raise FileNotFoundError("No acoustic Parquet files found.")

inventory = {
    path.name: inspect_file(path)
    for path in files
}

site_names = list(inventory)

band_sets = {
    name: set(data["bands"])
    for name, data in inventory.items()
}

common_bands = set.intersection(*band_sets.values())
all_bands = set.union(*band_sets.values())

non_band_sets = {
    name: set(data["non_band_columns"])
    for name, data in inventory.items()
}

common_non_band = set.intersection(*non_band_sets.values())
all_non_band = set.union(*non_band_sets.values())

schema_types = {}

for name, data in inventory.items():
    for column, dtype in data["schema"].items():
        schema_types.setdefault(column, {})[name] = dtype


report = {
    "site_count": len(files),
    "total_rows": sum(
        item["rows"] for item in inventory.values()
    ),
    "common_frequency_count": len(common_bands),
    "union_frequency_count": len(all_bands),
    "common_non_band_columns": sorted(common_non_band),
    "union_non_band_columns": sorted(all_non_band),
    "sites": inventory,
    "schema_type_differences": {
        column: types
        for column, types in schema_types.items()
        if len(set(types.values())) > 1
    }
}


frequency_rows = []

for band in sorted(all_bands):
    sites = [
        name for name, bands in band_sets.items()
        if band in bands
    ]

    frequency_rows.append({
        "frequency": band,
        "site_count": len(sites),
        "sites": ";".join(sites),
        "present_in_all_sites": len(sites) == len(files)
    })


metadata_reports = {}

for filename, key in [
    ("stations.csv", "station_id"),
    ("recorders.csv", "recorder_id")
]:
    path = METADATA / filename

    if path.exists():
        metadata_reports[filename] = inspect_metadata(
            path, key
        )


report["metadata"] = metadata_reports

with open(
    OUTPUT / "schema_inventory.json", "w"
) as f:
    json.dump(report, f, indent=2)

import csv

with open(
    OUTPUT / "frequency_coverage.csv",
    "w",
    newline=""
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "frequency",
            "site_count",
            "sites",
            "present_in_all_sites"
        ]
    )
    writer.writeheader()
    writer.writerows(frequency_rows)


print("=" * 65)
print("VESSEL SCHEMA HARMONIZATION")
print("=" * 65)

print(f"Sites: {len(files)}")
print(f"Total rows: {report['total_rows']:,}")
print(f"Common frequency bands: {len(common_bands)}")
print(f"Union frequency bands: {len(all_bands)}")
print(f"Common non-band columns: {len(common_non_band)}")
print(
    "Schema type differences:",
    len(report["schema_type_differences"])
)

print("\nMetadata:")
for filename, result in metadata_reports.items():
    print(filename, result)

print("\nSchema inventory saved.")
print("Frequency coverage saved.")
print("HARMONIZATION AUDIT COMPLETE.")
