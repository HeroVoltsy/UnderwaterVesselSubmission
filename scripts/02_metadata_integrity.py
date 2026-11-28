
from pathlib import Path
import json
import re

import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq
import pyarrow.compute as pc


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ACOUSTICS = DATA / "acoustics"
OUTPUT = ROOT / "outputs" / "validation"

OUTPUT.mkdir(parents=True, exist_ok=True)

BAND_PATTERN = re.compile(r"^TOL_", re.I)


def read_csv(path):
    return pacsv.read_csv(path)


def values(table, column):
    return table.column(column).to_pylist()


def uniqueness(table, column):
    data = values(table, column)
    nonnull = [x for x in data if x is not None]

    return {
        "rows": len(data),
        "unique": len(set(nonnull)),
        "nulls": len(data) - len(nonnull),
        "duplicates": len(nonnull) - len(set(nonnull))
    }


stations = read_csv(DATA / "stations.csv")
recorders = read_csv(DATA / "recorders.csv")

station_sites = set(values(stations, "site"))
recorder_sites = set(values(recorders, "site"))

station_report = {
    "rows": stations.num_rows,
    "site_uniqueness": uniqueness(stations, "site"),
    "site_names": values(stations, "site_name"),
    "coordinate_status_counts": {},
    "timezone_status_counts": {}
}

recorder_report = {
    "rows": recorders.num_rows,
    "site_uniqueness": uniqueness(recorders, "site"),
    "recorder_uniqueness": {
        "site_recorder_pairs": len(set(zip(
            values(recorders, "site"),
            values(recorders, "recorder")
        )))
    },
    "recorders_per_site": {},
    "declared_rows_total": sum(values(recorders, "rows"))
}


for column, report_key in [
    ("coordinate_status", "coordinate_status_counts"),
    ("acoustic_timezone_status", "timezone_status_counts")
]:
    data = values(stations, column)
    counts = {}

    for value in data:
        counts[value] = counts.get(value, 0) + 1

    station_report[report_key] = counts



for site in sorted(recorder_sites):
    recorder_report["recorders_per_site"][str(site)] = sum(
        1 for value in values(recorders, "site")
        if value == site
    )


metadata_integrity = {
    "station_sites_missing_from_recorders": sorted(
        station_sites - recorder_sites
    ),
    "recorder_sites_missing_from_stations": sorted(
        recorder_sites - station_sites
    )
}


observed = {}

for path in sorted(ACOUSTICS.glob("*.parquet")):
    parquet = pq.ParquetFile(path)
    schema = parquet.schema_arrow

    non_band = [
        field.name for field in schema
        if not BAND_PATTERN.match(field.name)
    ]

    observed[path.name] = {
        "rows": parquet.metadata.num_rows,
        "columns": non_band,
        "row_groups": parquet.metadata.num_row_groups
    }


metadata_integrity["acoustic_files"] = {}

for filename, info in observed.items():
    metadata_integrity["acoustic_files"][filename] = {
        "rows": info["rows"],
        "row_groups": info["row_groups"],
        "non_band_columns": info["columns"]
    }


# Compare recorder-declared and acoustic-observed row totals.
observed_total = sum(
    item["rows"] for item in observed.values()
)

declared_total = recorder_report["declared_rows_total"]

metadata_integrity["row_count_comparison"] = {
    "recorder_declared_total": declared_total,
    "acoustic_observed_total": observed_total,
    "difference": observed_total - declared_total,
    "matches": observed_total == declared_total
}


# Preserve station-recorder relationships.
mapping = []

recorder_sites_list = values(recorders, "site")
recorder_names = values(recorders, "recorder")
first_dates = values(recorders, "first_export_timestamp")
last_dates = values(recorders, "last_export_timestamp")
declared_rows = values(recorders, "rows")

for i in range(recorders.num_rows):
    mapping.append({
        "site": recorder_sites_list[i],
        "recorder": recorder_names[i],
        "first_export_timestamp": first_dates[i],
        "last_export_timestamp": last_dates[i],
        "declared_rows": declared_rows[i]
    })


import csv

with open(
    OUTPUT / "site_recorder_mapping.csv",
    "w",
    newline=""
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=mapping[0].keys()
    )
    writer.writeheader()
    writer.writerows(mapping)


report = {
    "stations": station_report,
    "recorders": recorder_report,
    "referential_integrity": metadata_integrity
}

with open(
    OUTPUT / "station_integrity.json",
    "w"
) as f:
    json.dump(report, f, indent=2, default=str)


print("=" * 65)
print("VESSEL METADATA INTEGRITY")
print("=" * 65)

print("\nStations:")
print(json.dumps(station_report, indent=2))

print("\nRecorders:")
print(json.dumps(recorder_report, indent=2))

print("\nReferential integrity:")
print(json.dumps(metadata_integrity, indent=2))

print("\nOutputs:", OUTPUT)
print("METADATA AUDIT COMPLETE")
