
from pathlib import Path
import json
import re

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path.home() / "Projects" / "UnderwaterVesselProject"
DATA = ROOT / "data" / "acoustics"
TEST = ROOT / "Test.csv"
OUT = ROOT / "outputs" / "eda"

OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
SAMPLE_CAP = 10_000
BATCH_SIZE = 65_536

rng = np.random.default_rng(SEED)

# ---------------------------------------------------------
# 1. Recover the competition's 25 frequency bands
# ---------------------------------------------------------

test_columns = pd.read_csv(TEST, nrows=0).columns.tolist()

test_bands = sorted(
    {
        match.group(1)
        for column in test_columns
        if (match := re.fullmatch(r"m\d{2}_(TOL_.+)", column))
    },
    key=lambda x: float(x.replace("TOL_", ""))
)

if len(test_bands) != 25:
    raise ValueError(f"Expected 25 competition bands, found {len(test_bands)}")

print(f"Competition frequency bands: {len(test_bands)}")
print(test_bands)

# ---------------------------------------------------------
# 2. Process each site independently
# ---------------------------------------------------------

site_summaries = []
band_summaries = []
sample_frames = []
mapping_report = {}

for file in sorted(DATA.glob("*.parquet")):
    pf = pq.ParquetFile(file)
    schema = pf.schema_arrow.names

    source_bands = [c for c in schema if c.startswith("TOL_")]

    source_by_frequency = {}
    for column in source_bands:
        frequency = float(column.replace("TOL_", ""))
        if frequency in source_by_frequency:
            raise ValueError(f"Duplicate frequency in {file.name}: {frequency}")
        source_by_frequency[frequency] = column

    selected_bands = []
    missing_bands = []

    for band in test_bands:
        frequency = float(band.replace("TOL_", ""))
        source_column = source_by_frequency.get(frequency)

        if source_column is None:
            missing_bands.append(band)
        else:
            selected_bands.append(source_column)

    mapping_report[file.stem] = {
        "matched_bands": selected_bands,
        "missing_bands": missing_bands,
    }

    if missing_bands:
        print(f"WARNING: {file.name} missing {missing_bands}")
        continue

    columns = selected_bands + [
        "dur",
        "qc_duration_ge55",
        "qc_25band_finite",
        "qc_25band_spread_ge6",
    ]

    total_rows = pf.metadata.num_rows
    sample_probability = min(1.0, SAMPLE_CAP / total_rows)

    missing_counts = np.zeros(25, dtype=np.int64)
    finite_counts = np.zeros(25, dtype=np.int64)

    duration_true = 0
    finite_qc_true = 0
    spread_qc_true = 0

    sampled_values = []
    sampled_durations = []

    for batch in pf.iter_batches(
        batch_size=BATCH_SIZE,
        columns=columns,
    ):
        frame = batch.to_pandas()

        X = frame[selected_bands].to_numpy(dtype=np.float32)

        finite = np.isfinite(X)
        missing_counts += (~finite).sum(axis=0)
        finite_counts += finite.sum(axis=0)

        duration_true += int(
            frame["qc_duration_ge55"].fillna(False).sum()
        )
        finite_qc_true += int(
            frame["qc_25band_finite"].fillna(False).sum()
        )
        spread_qc_true += int(
            frame["qc_25band_spread_ge6"].fillna(False).sum()
        )

        mask = rng.random(len(frame)) < sample_probability

        if mask.any():
            sampled_values.append(X[mask])
            sampled_durations.append(
                frame.loc[mask, "dur"].to_numpy(dtype=np.float32)
            )

    if sampled_values:
        sample = np.concatenate(sampled_values, axis=0)
        durations = np.concatenate(sampled_durations)
    else:
        sample = np.empty((0, 25), dtype=np.float32)
        durations = np.empty(0, dtype=np.float32)

    if len(sample) > SAMPLE_CAP:
        indices = rng.choice(len(sample), SAMPLE_CAP, replace=False)
        sample = sample[indices]
        durations = durations[indices]

    site = file.stem

    site_summaries.append({
        "site": site,
        "rows": total_rows,
        "sample_rows": len(sample),
        "qc_duration_ge55_rate": duration_true / total_rows,
        "qc_25band_finite_rate": finite_qc_true / total_rows,
        "qc_25band_spread_ge6_rate": spread_qc_true / total_rows,
        "duration_sample_min": float(np.nanmin(durations)),
        "duration_sample_median": float(np.nanmedian(durations)),
        "duration_sample_max": float(np.nanmax(durations)),
    })

    for j, band in enumerate(test_bands):
        values = sample[:, j]
        values = values[np.isfinite(values)]

        if len(values):
            quantiles = np.quantile(
                values,
                [0.01, 0.25, 0.50, 0.75, 0.99]
            )

            band_summaries.append({
                "site": site,
                "band": band,
                "finite_count_full": int(finite_counts[j]),
                "missing_count_full": int(missing_counts[j]),
                "missing_rate_full": float(
                    missing_counts[j] / total_rows
                ),
                "sample_count": len(values),
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
                "min": float(np.min(values)),
                "q01": float(quantiles[0]),
                "q25": float(quantiles[1]),
                "median": float(quantiles[2]),
                "q75": float(quantiles[3]),
                "q99": float(quantiles[4]),
                "max": float(np.max(values)),
            })

    if len(sample):
        sample_frame = pd.DataFrame(sample, columns=test_bands)
        sample_frame.insert(0, "site", site)
        sample_frame["dur"] = durations
        sample_frames.append(sample_frame)

    print(f"Processed {site}: {total_rows:,} rows")

# ---------------------------------------------------------
# 3. Export results
# ---------------------------------------------------------

site_df = pd.DataFrame(site_summaries)
band_df = pd.DataFrame(band_summaries)

site_df.to_csv(OUT / "site_quality_summary.csv", index=False)
band_df.to_csv(OUT / "frequency_distribution_summary.csv", index=False)

if sample_frames:
    pd.concat(sample_frames, ignore_index=True).to_csv(
        OUT / "eda_sample.csv",
        index=False
    )

with open(OUT / "frequency_mapping.json", "w") as f:
    json.dump(mapping_report, f, indent=2)

report = {
    "sites_processed": len(site_df),
    "total_rows_processed": int(site_df["rows"].sum()),
    "competition_bands": test_bands,
    "sample_cap_per_site": SAMPLE_CAP,
    "seed": SEED,
    "mapping": mapping_report,
}

with open(OUT / "eda_report.json", "w") as f:
    json.dump(report, f, indent=2)

print("\nEDA COMPLETE")
print(site_df.to_string(index=False))
print(f"\nOutputs: {OUT}")
