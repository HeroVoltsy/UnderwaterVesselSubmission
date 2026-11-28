
from pathlib import Path
import gc
import warnings

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

warnings.filterwarnings("ignore")

# =========================================================
# CONFIGURATION
# =========================================================

ROOT = Path(".")
DATA_DIR = ROOT / "data" / "acoustics"
EDA_SAMPLE = ROOT / "outputs" / "eda" / "eda_sample.csv"
OUT = ROOT / "outputs" / "temporal_diagnostics"

OUT.mkdir(parents=True, exist_ok=True)

LAGS = [1, 5, 10]
CONTINUITY_TOLERANCE = 10
MAX_TRAJECTORY_ROWS = 3000

# =========================================================
# 1. LOAD FEATURES AND FIT SHARED PCA
# =========================================================

header = pd.read_csv(EDA_SAMPLE, nrows=0)
FEATURES = [c for c in header.columns if c.startswith("TOL_")]

if len(FEATURES) != 25:
    raise ValueError(
        f"Expected 25 frequency features, found {len(FEATURES)}"
    )

sample = pd.read_csv(EDA_SAMPLE, usecols=FEATURES)
sample = sample.replace([np.inf, -np.inf], np.nan).dropna()

scaler = StandardScaler()
X_sample = scaler.fit_transform(sample[FEATURES])

pca = PCA(n_components=3, random_state=42)
pca.fit(X_sample)

print("PCA explained variance:")
print(pca.explained_variance_ratio_)
print("Number of features:", len(FEATURES))

del sample, X_sample
gc.collect()

# =========================================================
# 2. HELPER FUNCTIONS
# =========================================================

def summarize(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return {
            "count": 0,
            "mean": np.nan,
            "median": np.nan,
            "q90": np.nan,
            "q95": np.nan,
            "q99": np.nan,
            "q999": np.nan,
            "max": np.nan,
        }

    return {
        "count": len(values),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "q90": float(np.quantile(values, 0.90)),
        "q95": float(np.quantile(values, 0.95)),
        "q99": float(np.quantile(values, 0.99)),
        "q999": float(np.quantile(values, 0.999)),
        "max": float(np.max(values)),
    }


def autocorrelation_pairs(segments, lag):
    """
    Pooled Pearson autocorrelation from pairs within
    continuous valid recording segments.

    No pairs cross segment boundaries.
    """

    left = []
    right = []

    for values in segments:
        if len(values) <= lag:
            continue

        left.append(values[:-lag])
        right.append(values[lag:])

    if not left:
        return np.nan, 0

    x = np.concatenate(left)
    y = np.concatenate(right)

    if len(x) < 3:
        return np.nan, len(x)

    if np.std(x) == 0 or np.std(y) == 0:
        return np.nan, len(x)

    return float(np.corrcoef(x, y)[0, 1]), len(x)


# =========================================================
# 3. OUTPUT COLLECTIONS
# =========================================================

gap_results = []
transition_results = []
dependence_results = []
trajectory_results = []

parquet_files = sorted(DATA_DIR.glob("*.parquet"))

if not parquet_files:
    raise FileNotFoundError(f"No Parquet files found in {DATA_DIR}")

# =========================================================
# 4. PROCESS EACH SITE
# =========================================================

for file_idx, path in enumerate(parquet_files, 1):

    print(f"\n[{file_idx}/{len(parquet_files)}] {path.name}")

    columns = [
        "site",
        "recorder",
        "t",
        "dur",
        "qc_25band_finite",
        *FEATURES,
    ]

    table = pq.read_table(path, columns=columns)
    df = table.to_pandas()

    df["t"] = pd.to_datetime(df["t"], errors="coerce")

    df = df.dropna(
        subset=["site", "recorder", "t", "dur"]
    )

    df = df.sort_values(
        ["recorder", "t"]
    ).reset_index(drop=True)

    X = df[FEATURES].to_numpy(dtype=np.float32)

    valid = (
        np.isfinite(X).all(axis=1)
        & df["qc_25band_finite"]
            .fillna(False)
            .to_numpy(dtype=bool)
    )

    df["valid"] = valid

    # Descriptive feature index, not physical acoustic energy.
    df["profile_mean"] = np.nanmean(X, axis=1)

    # Shared scaler and PCA transformation.
    # Invalid rows are transformed for array consistency,
    # but excluded from temporal analysis below.
    X_clean = np.where(np.isfinite(X), X, 0)

    X_scaled = scaler.transform(X_clean)
    scores = pca.transform(X_scaled)

    df["PC1"] = scores[:, 0]
    df["PC2"] = scores[:, 1]
    df["PC3"] = scores[:, 2]

    # =====================================================
    # 5. RECORDER-LEVEL ANALYSIS
    # =====================================================

    for recorder, g in df.groupby("recorder", sort=False):

        g = g.sort_values("t").reset_index(drop=True)

        site = g["site"].iloc[0]

        durations = g["dur"].to_numpy(dtype=float)
        validity = g["valid"].to_numpy(dtype=bool)

        # -------------------------------------------------
        # CORRECT TIMESTAMP DIFFERENCES
        # -------------------------------------------------
        #
        # Parquet timestamps are timestamp[ms].
        # Pandas .dt.total_seconds() correctly converts
        # datetime differences regardless of storage unit.
        #
        # delta[i] represents t[i+1] - t[i], in seconds.
        # -------------------------------------------------

        delta = (
            g["t"]
            .diff()
            .dt.total_seconds()
            .to_numpy()[1:]
        )

        # Time between the end of recording i and
        # the start of recording i+1.
        gap_after_duration = delta - durations[:-1]

        # -------------------------------------------------
        # GAP DIAGNOSTICS
        # -------------------------------------------------

        valid_intervals = np.isfinite(delta) & (delta > 0)

        interval_values = delta[valid_intervals]

        gap_values = gap_after_duration[valid_intervals]
        gap_values = gap_values[np.isfinite(gap_values)]

        # Actual positive gaps only.
        positive_gaps = gap_values[gap_values > 0]

        gap_stats = summarize(positive_gaps)
        interval_stats = summarize(interval_values)

        gap_results.append({
            "site": site,
            "recorder": recorder,

            "positive_gap_count": gap_stats["count"],
            "positive_gap_median_sec": gap_stats["median"],
            "positive_gap_q90_sec": gap_stats["q90"],
            "positive_gap_q99_sec": gap_stats["q99"],
            "positive_gap_max_sec": gap_stats["max"],

            "median_interval_sec": interval_stats["median"],
            "q99_interval_sec": interval_stats["q99"],

            "gaps_gt_10s": int(np.sum(positive_gaps > 10)),
            "gaps_gt_60s": int(np.sum(positive_gaps > 60)),
            "gaps_gt_5min": int(np.sum(positive_gaps > 300)),
            "gaps_gt_1hr": int(np.sum(positive_gaps > 3600)),

            "overlap_count": int(np.sum(
                np.isfinite(delta) & (gap_after_duration < 0)
            )),

            "zero_gap_count": int(np.sum(
                np.isfinite(delta)
                & (np.abs(gap_after_duration) <= 1)
            )),
        })

        # -------------------------------------------------
        # CONTINUITY MASK
        # -------------------------------------------------

        continuity = np.zeros(len(g), dtype=bool)

        continuity[1:] = (
            validity[1:]
            & validity[:-1]
            & np.isfinite(delta)
            & (delta > 0)
            & (
                delta
                <= durations[:-1] + CONTINUITY_TOLERANCE
            )
        )

        # Each discontinuity starts a new segment.
        segment_id = np.cumsum(~continuity)

        g["segment_id"] = segment_id

        # -------------------------------------------------
        # SEGMENT EXTRACTION
        # -------------------------------------------------

        segments = {
            "profile_mean": [],
            "PC1": [],
            "PC2": [],
            "PC3": [],
        }

        for sid in np.unique(segment_id):

            idx = np.where(
                (segment_id == sid) & validity
            )[0]

            if len(idx) == 0:
                continue

            for feature in segments:
                segments[feature].append(
                    g.loc[idx, feature].to_numpy(dtype=float)
                )

        # -------------------------------------------------
        # TEMPORAL AUTOCORRELATION
        # -------------------------------------------------

        dep = {
            "site": site,
            "recorder": recorder,
            "valid_rows": int(validity.sum()),
            "continuous_segments": len(segments["PC1"]),
        }

        for feature, values in segments.items():

            for lag in LAGS:

                corr, n_pairs = autocorrelation_pairs(
                    values,
                    lag
                )

                dep[f"{feature}_acf_lag{lag}"] = corr
                dep[f"{feature}_pairs_lag{lag}"] = n_pairs

        dependence_results.append(dep)

        # -------------------------------------------------
        # WITHIN-RECORDER TRANSITIONS
        # -------------------------------------------------

        transition_idx = np.where(continuity)[0]

        if len(transition_idx):

            X_rec = g[FEATURES].to_numpy(dtype=np.float32)

            differences = (
                X_rec[transition_idx]
                - X_rec[transition_idx - 1]
            )

            spectral_rmse = np.sqrt(
                np.mean(differences ** 2, axis=1)
            )

            pc_values = g[
                ["PC1", "PC2", "PC3"]
            ].to_numpy(dtype=float)

            pc_differences = (
                pc_values[transition_idx]
                - pc_values[transition_idx - 1]
            )

            pc_change = np.sqrt(
                np.sum(pc_differences ** 2, axis=1)
            )

            transition_results.append({
                "site": site,
                "recorder": recorder,
                "transitions": len(spectral_rmse),

                **{
                    f"rmse_{k}": v
                    for k, v in summarize(spectral_rmse).items()
                },

                "pc_change_median": float(
                    np.median(pc_change)
                ),

                "pc_change_q99": float(
                    np.quantile(pc_change, 0.99)
                ),

                "pc_change_max": float(
                    np.max(pc_change)
                ),
            })

        # -------------------------------------------------
        # PCA TRAJECTORY SAMPLE
        # -------------------------------------------------

        valid_g = g.loc[g["valid"]].copy()

        if len(valid_g):

            step = max(
                1,
                len(valid_g) // MAX_TRAJECTORY_ROWS
            )

            trajectory = valid_g.iloc[::step][
                [
                    "site",
                    "recorder",
                    "t",
                    "segment_id",
                    "PC1",
                    "PC2",
                    "PC3",
                ]
            ].copy()

            trajectory_results.append(trajectory)

    del df, X, X_clean, X_scaled, scores, table
    gc.collect()

# =========================================================
# 6. SAVE CSV OUTPUTS
# =========================================================

gap_df = pd.DataFrame(gap_results)
transition_df = pd.DataFrame(transition_results)
dependence_df = pd.DataFrame(dependence_results)

trajectory_df = pd.concat(
    trajectory_results,
    ignore_index=True
)

gap_df.to_csv(
    OUT / "gap_duration_by_recorder.csv",
    index=False
)

transition_df.to_csv(
    OUT / "transition_by_recorder.csv",
    index=False
)

dependence_df.to_csv(
    OUT / "temporal_dependence_by_recorder.csv",
    index=False
)

trajectory_df.to_csv(
    OUT / "pca_trajectory_sample.csv",
    index=False
)

# =========================================================
# 7. AUTOCORRELATION PLOT
# =========================================================

acf_cols = [
    "PC1_acf_lag1",
    "PC1_acf_lag5",
    "PC1_acf_lag10",
]

plot_df = dependence_df.set_index("recorder")[acf_cols]

ax = plot_df.plot(
    kind="bar",
    figsize=(15, 6),
    width=0.8
)

ax.set_title("PC1 Temporal Autocorrelation by Recorder")
ax.set_ylabel("Pearson autocorrelation")
ax.set_xlabel("")
ax.axhline(0, linewidth=0.8)

plt.xticks(rotation=75, ha="right")
plt.tight_layout()

plt.savefig(
    OUT / "01_temporal_autocorrelation.png",
    dpi=160
)

plt.close()

# =========================================================
# 8. TRANSITION DISTRIBUTION PLOT
# =========================================================

fig, ax = plt.subplots(figsize=(12, 6))

for _, row in transition_df.iterrows():

    ax.scatter(
        row["rmse_median"],
        row["rmse_q99"],
        alpha=0.75
    )

    ax.annotate(
        row["recorder"].split("_")[0],
        (row["rmse_median"], row["rmse_q99"]),
        fontsize=7
    )

ax.set_title(
    "Within-Recorder Spectral Transition Distribution"
)

ax.set_xlabel("Median transition RMSE")
ax.set_ylabel("99th percentile transition RMSE")
ax.grid(alpha=0.2)

plt.tight_layout()

plt.savefig(
    OUT / "02_transition_distributions.png",
    dpi=160
)

plt.close()

# =========================================================
# 9. PCA TEMPORAL TRAJECTORIES
# =========================================================

recorders = (
    trajectory_df.groupby("recorder")
    .size()
    .sort_values(ascending=False)
    .head(6)
    .index
)

fig, axes = plt.subplots(
    len(recorders),
    1,
    figsize=(14, 3 * len(recorders)),
    squeeze=False
)

for ax, recorder in zip(axes[:, 0], recorders):

    g = trajectory_df[
        trajectory_df["recorder"] == recorder
    ].sort_values("t")

    # Plot each segment separately to avoid connecting
    # observations across recording interruptions.
    for _, segment in g.groupby("segment_id"):

        if len(segment) < 2:
            continue

        ax.plot(
            segment["t"],
            segment["PC1"],
            linewidth=0.7
        )

    ax.set_title(recorder)
    ax.set_ylabel("PC1")
    ax.grid(alpha=0.2)

plt.tight_layout()

plt.savefig(
    OUT / "03_pca_trajectories.png",
    dpi=160
)

plt.close()

# =========================================================
# 10. PRINT RESULTS
# =========================================================

print("\n" + "=" * 65)
print("GAP DURATION SUMMARY")
print("=" * 65)

print(
    gap_df[
        [
            "site",
            "recorder",
            "positive_gap_count",
            "positive_gap_median_sec",
            "positive_gap_q90_sec",
            "positive_gap_q99_sec",
            "positive_gap_max_sec",
            "gaps_gt_60s",
            "gaps_gt_5min",
            "gaps_gt_1hr",
            "overlap_count",
        ]
    ].to_string(index=False)
)

print("\n" + "=" * 65)
print("WITHIN-RECORDER TRANSITION SUMMARY")
print("=" * 65)

print(
    transition_df[
        [
            "site",
            "recorder",
            "transitions",
            "rmse_median",
            "rmse_q90",
            "rmse_q99",
            "rmse_max",
        ]
    ].to_string(index=False)
)

print("\n" + "=" * 65)
print("PC1 TEMPORAL DEPENDENCE")
print("=" * 65)

print(
    dependence_df[
        [
            "site",
            "recorder",
            "PC1_acf_lag1",
            "PC1_acf_lag5",
            "PC1_acf_lag10",
            "PC1_pairs_lag1",
            "PC1_pairs_lag5",
            "PC1_pairs_lag10",
        ]
    ].to_string(index=False)
)

print("\n" + "=" * 65)
print("PCA EXPLAINED VARIANCE")
print("=" * 65)

print(pca.explained_variance_ratio_)

print("\nSaved outputs to:", OUT)
