
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import matplotlib.pyplot as plt

ROOT = Path.home() / "Projects" / "UnderwaterVesselProject"
DATA = ROOT / "data" / "acoustics"
OUT = ROOT / "outputs" / "temporal_eda"
PLOTS = OUT / "plots"

PLOTS.mkdir(parents=True, exist_ok=True)

BANDS = [
    "TOL_31.6", "TOL_39.8", "TOL_50.1", "TOL_63.1",
    "TOL_79.4", "TOL_100", "TOL_125.9", "TOL_158.5",
    "TOL_199.5", "TOL_251.2", "TOL_316.2", "TOL_398.1",
    "TOL_501.2", "TOL_631", "TOL_794.3", "TOL_1000",
    "TOL_1258.9", "TOL_1584.9", "TOL_1995.3",
    "TOL_2511.9", "TOL_3162.3", "TOL_3981.1",
    "TOL_5011.9", "TOL_6309.6", "TOL_7943.3",
]

META = [
    "site", "recorder", "file_date", "t", "dur",
    "qc_duration_ge55", "qc_25band_finite",
]

files = sorted(DATA.glob("*.parquet"))

if not files:
    raise FileNotFoundError(f"No Parquet files found: {DATA}")

temporal_parts = []
daily_parts = []
monthly_parts = []
recorder_parts = []
transition_parts = []

print("=" * 70)
print("TEMPORAL EXPLORATORY DATA ANALYSIS")
print("=" * 70)

for file in files:
    print(f"\nProcessing {file.name}")

    schema = pq.read_schema(file)
    columns = META + BANDS

    missing = set(columns) - set(schema.names)
    if missing:
        raise ValueError(f"{file.name} missing: {sorted(missing)}")

    df = pq.read_table(
        file,
        columns=columns
    ).to_pandas()

    df["t"] = pd.to_datetime(df["t"], errors="coerce")
    df[BANDS] = df[BANDS].replace([np.inf, -np.inf], np.nan)

    df = df.dropna(
        subset=["site", "recorder", "t", "dur"]
    ).copy()

    df = df.sort_values(
        ["site", "recorder", "t"]
    ).reset_index(drop=True)

    # Quality-control coverage is retained as metadata.
    # Do not silently treat QC failures as zero-valued acoustics.
    valid = (
        df["qc_25band_finite"].fillna(False)
        & df[BANDS].notna().all(axis=1)
    )

    df["acoustic_valid"] = valid
    df["profile_mean"] = df[BANDS].mean(axis=1)
    df["profile_std"] = df[BANDS].std(axis=1)

    df["hour"] = df["t"].dt.hour
    df["day"] = df["t"].dt.date
    df["month"] = df["t"].dt.to_period("M").astype(str)
    df["weekday"] = df["t"].dt.dayofweek

    # --------------------------------------------------
    # TEMPORAL COVERAGE
    # --------------------------------------------------

    temporal_parts.append(
        df.groupby("site").agg(
            rows=("t", "size"),
            recorders=("recorder", "nunique"),
            first_timestamp=("t", "min"),
            last_timestamp=("t", "max"),
            valid_acoustic_rows=("acoustic_valid", "sum"),
            median_duration=("dur", "median"),
            mean_duration=("dur", "mean"),
            short_duration_fraction=("dur", lambda x: (x < 55).mean()),
        ).reset_index()
    )

    # --------------------------------------------------
    # DAILY / MONTHLY ACOUSTIC SUMMARY
    # --------------------------------------------------

    valid_df = df[df["acoustic_valid"]].copy()

    if not valid_df.empty:
        daily_parts.append(
            valid_df.groupby(["site", "day"]).agg(
                observations=("t", "size"),
                mean_profile=("profile_mean", "mean"),
                median_profile=("profile_mean", "median"),
                profile_std=("profile_mean", "std"),
            ).reset_index()
        )

        monthly_parts.append(
            valid_df.groupby(["site", "month"]).agg(
                observations=("t", "size"),
                mean_profile=("profile_mean", "mean"),
                median_profile=("profile_mean", "median"),
                profile_std=("profile_mean", "std"),
            ).reset_index()
        )

    # --------------------------------------------------
    # RECORDER INTERVALS AND TRANSITIONS
    # --------------------------------------------------

    for (site, recorder), g in df.groupby(
        ["site", "recorder"],
        sort=False
    ):
        g = g.sort_values("t").reset_index(drop=True)

        delta = g["t"].diff().dt.total_seconds()
        previous_duration = g["dur"].shift(1)

        gap = delta - previous_duration

        positive_delta = delta[delta > 0]

        recorder_parts.append({
            "site": site,
            "recorder": recorder,
            "rows": len(g),
            "first_timestamp": g["t"].min(),
            "last_timestamp": g["t"].max(),
            "median_interval_sec": positive_delta.median(),
            "p95_interval_sec": positive_delta.quantile(0.95),
            "median_gap_after_duration_sec": gap[delta > 0].median(),
            "positive_gap_fraction": (gap[delta > 0] > 10).mean(),
            "overlap_fraction": (gap[delta > 0] < -10).mean(),
            "duration_median": g["dur"].median(),
            "duration_p95": g["dur"].quantile(0.95),
        })

        mask = (
            (delta > 0)
            & (delta <= previous_duration + 10)
            & g["acoustic_valid"]
            & g["acoustic_valid"].shift(1, fill_value=False)
        )

        idx = np.flatnonzero(mask.to_numpy())

        if len(idx):
            X = g[BANDS].to_numpy(dtype=float)

            changes = np.sqrt(
                np.mean(
                    (X[idx] - X[idx - 1]) ** 2,
                    axis=1
                )
            )

            for i, value in zip(idx, changes):
                transition_parts.append({
                    "site": site,
                    "recorder": recorder,
                    "timestamp": g.loc[i, "t"],
                    "interval_sec": delta.iloc[i],
                    "spectral_change_rmse": value,
                    "previous_profile_mean": g.loc[i - 1, "profile_mean"],
                    "current_profile_mean": g.loc[i, "profile_mean"],
                })

    del df


# --------------------------------------------------
# SAVE TABLES
# --------------------------------------------------

coverage = pd.concat(temporal_parts, ignore_index=True)
daily = pd.concat(daily_parts, ignore_index=True) if daily_parts else pd.DataFrame()
monthly = pd.concat(monthly_parts, ignore_index=True) if monthly_parts else pd.DataFrame()
recorders = pd.DataFrame(recorder_parts)
transitions = pd.DataFrame(transition_parts)

coverage.to_csv(OUT / "site_temporal_coverage.csv", index=False)
daily.to_csv(OUT / "daily_acoustic_summary.csv", index=False)
monthly.to_csv(OUT / "monthly_acoustic_summary.csv", index=False)
recorders.to_csv(OUT / "recorder_interval_summary.csv", index=False)
transitions.to_csv(OUT / "consecutive_spectral_changes.csv", index=False)


# --------------------------------------------------
# PLOT 1: RECORDING COVERAGE BY SITE
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(12, 6))

plot_data = coverage.sort_values("first_timestamp")

for _, row in plot_data.iterrows():
    ax.plot(
        [row["first_timestamp"], row["last_timestamp"]],
        [row["site"], row["site"]],
        linewidth=5,
        solid_capstyle="butt"
    )

ax.set_title("Recording Coverage by Site")
ax.set_xlabel("Timestamp")
ax.set_ylabel("Site")
fig.autofmt_xdate()
fig.tight_layout()
fig.savefig(PLOTS / "01_recording_coverage.png", dpi=150)
plt.close(fig)


# --------------------------------------------------
# PLOT 2: DAILY PROFILE MEAN
# --------------------------------------------------

if not daily.empty:
    fig, ax = plt.subplots(figsize=(14, 6))

    for site, g in daily.groupby("site"):
        g = g.sort_values("day")
        ax.plot(
            pd.to_datetime(g["day"]),
            g["mean_profile"],
            label=site,
            alpha=0.8
        )

    ax.set_title("Daily Mean Acoustic Profile by Site")
    ax.set_xlabel("Date")
    ax.set_ylabel("Mean of 25 recorded band values")
    ax.legend(fontsize=7, ncol=2)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(PLOTS / "02_daily_profile_mean.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------
# PLOT 3: MONTHLY PROFILE MEAN
# --------------------------------------------------

if not monthly.empty:
    fig, ax = plt.subplots(figsize=(14, 6))

    for site, g in monthly.groupby("site"):
        g = g.sort_values("month")
        ax.plot(
            g["month"],
            g["mean_profile"],
            marker="o",
            label=site,
            alpha=0.8
        )

    ax.set_title("Monthly Mean Acoustic Profile by Site")
    ax.set_xlabel("Month")
    ax.set_ylabel("Mean of 25 recorded band values")
    ax.tick_params(axis="x", rotation=45)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(PLOTS / "03_monthly_profile_mean.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------
# PLOT 4: SPECTRAL CHANGE DISTRIBUTION
# --------------------------------------------------

if not transitions.empty:
    fig, ax = plt.subplots(figsize=(11, 6))

    values = transitions["spectral_change_rmse"].dropna()

    ax.hist(values, bins=80)
    ax.set_title("Consecutive Recording Spectral Changes")
    ax.set_xlabel("25-band spectral change RMSE")
    ax.set_ylabel("Count")

    fig.tight_layout()
    fig.savefig(PLOTS / "04_spectral_change_distribution.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------
# PLOT 5: RECORDER GAP DISTRIBUTION
# --------------------------------------------------

if not recorders.empty:
    fig, ax = plt.subplots(figsize=(11, 6))

    values = recorders["median_gap_after_duration_sec"].dropna()

    ax.hist(values, bins=60)
    ax.set_title("Recorder Median Gap After Duration")
    ax.set_xlabel("Gap in seconds")
    ax.set_ylabel("Recorder count")

    fig.tight_layout()
    fig.savefig(PLOTS / "05_recorder_gap_distribution.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------
# REPORT
# --------------------------------------------------

print("\n=== SITE COVERAGE ===")
print(coverage.to_string(index=False))

print("\n=== RECORDER INTERVAL SUMMARY ===")
print(
    recorders[
        [
            "site", "recorder", "rows",
            "median_interval_sec",
            "median_gap_after_duration_sec",
            "positive_gap_fraction",
        ]
    ].to_string(index=False)
)

print("\n=== CONSECUTIVE TRANSITIONS ===")
if not transitions.empty:
    print(
        transitions["spectral_change_rmse"]
        .describe(percentiles=[0.50, 0.90, 0.95, 0.99])
    )

print("\nOutputs saved to:", OUT)
