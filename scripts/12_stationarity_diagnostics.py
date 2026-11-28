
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
OUT = ROOT / "outputs" / "stationarity_diagnostics"

OUT.mkdir(parents=True, exist_ok=True)

LAGS = [1, 5, 10]

CONTINUITY_TOLERANCE = 10
MIN_SEGMENT_LENGTH = 30

ROLLING_WINDOW = 60
CHANGE_WINDOW = 30

MAX_ROLLING_ROWS_PER_RECORDER = 2000
TOP_CHANGE_CANDIDATES = 5

# =========================================================
# 1. FIT SHARED SCALER AND PCA
# =========================================================

header = pd.read_csv(EDA_SAMPLE, nrows=0)

FEATURES = [
    c for c in header.columns
    if c.startswith("TOL_")
]

if len(FEATURES) != 25:
    raise ValueError(
        f"Expected 25 features, found {len(FEATURES)}"
    )

sample = pd.read_csv(
    EDA_SAMPLE,
    usecols=FEATURES
)

sample = (
    sample.replace([np.inf, -np.inf], np.nan)
    .dropna()
)

scaler = StandardScaler()
X_sample = scaler.fit_transform(sample[FEATURES])

pca = PCA(n_components=3, random_state=42)
pca.fit(X_sample)

print("PCA explained variance:")
print(pca.explained_variance_ratio_)

del sample, X_sample
gc.collect()

# =========================================================
# 2. HELPER FUNCTIONS
# =========================================================

def acf(values, lag):
    values = np.asarray(values, dtype=float)

    if len(values) <= lag + 2:
        return np.nan

    x = values[:-lag]
    y = values[lag:]

    if np.std(x) == 0 or np.std(y) == 0:
        return np.nan

    return float(np.corrcoef(x, y)[0, 1])


def detrend_linear(values):
    values = np.asarray(values, dtype=float)

    if len(values) < 3:
        return values - np.mean(values)

    x = np.arange(len(values), dtype=float)
    x = (x - x.mean()) / max(x.std(), 1.0)

    slope, intercept = np.polyfit(x, values, 1)

    return values - (slope * x + intercept)


def distribution_summary(values):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]

    if len(x) == 0:
        return {
            "count": 0,
            "mean": np.nan,
            "std": np.nan,
            "skew": np.nan,
            "excess_kurtosis": np.nan,
            "q01": np.nan,
            "q05": np.nan,
            "median": np.nan,
            "q95": np.nan,
            "q99": np.nan,
            "max_abs": np.nan,
        }

    centered = x - np.mean(x)
    std = np.std(x)

    if std > 0:
        z = centered / std
        skew = np.mean(z ** 3)
        excess_kurtosis = np.mean(z ** 4) - 3
    else:
        skew = np.nan
        excess_kurtosis = np.nan

    return {
        "count": len(x),
        "mean": float(np.mean(x)),
        "std": float(std),
        "skew": float(skew),
        "excess_kurtosis": float(excess_kurtosis),
        "q01": float(np.quantile(x, 0.01)),
        "q05": float(np.quantile(x, 0.05)),
        "median": float(np.median(x)),
        "q95": float(np.quantile(x, 0.95)),
        "q99": float(np.quantile(x, 0.99)),
        "max_abs": float(np.max(np.abs(x))),
    }


def rolling_change_scores(values, window):
    """
    Compare adjacent windows of equal length.

    Score is the absolute difference in window means,
    divided by pooled within-window standard deviation.

    Exploratory score, not a p-value.
    """

    x = np.asarray(values, dtype=float)

    if len(x) < 2 * window:
        return np.array([]), np.array([], dtype=int)

    series = pd.Series(x)

    mean = series.rolling(
        window=window,
        min_periods=window
    ).mean().to_numpy()

    var = series.rolling(
        window=window,
        min_periods=window
    ).var(ddof=1).to_numpy()

    before_mean = mean[:-window]
    after_mean = mean[window:]

    before_var = var[:-window]
    after_var = var[window:]

    pooled_sd = np.sqrt(
        (before_var + after_var) / 2
    )

    scores = np.abs(
        after_mean - before_mean
    ) / np.maximum(pooled_sd, 1e-8)

    positions = np.arange(len(scores)) + window

    valid = (
        np.isfinite(scores)
        & np.isfinite(pooled_sd)
    )

    return scores[valid], positions[valid]


# =========================================================
# 3. RESULT COLLECTIONS
# =========================================================

acf_results = []
increment_results = []
rolling_results = []
change_results = []
rolling_plot_data = []

parquet_files = sorted(DATA_DIR.glob("*.parquet"))

if not parquet_files:
    raise FileNotFoundError(
        f"No Parquet files found in {DATA_DIR}"
    )

# =========================================================
# 4. PROCESS PARQUET FILES
# =========================================================

for file_idx, path in enumerate(parquet_files, 1):

    print(
        f"\n[{file_idx}/{len(parquet_files)}] "
        f"Processing {path.name}"
    )

    columns = [
        "site",
        "recorder",
        "t",
        "dur",
        "qc_25band_finite",
        *FEATURES,
    ]

    table = pq.read_table(
        path,
        columns=columns
    )

    df = table.to_pandas()

    df["t"] = pd.to_datetime(
        df["t"],
        errors="coerce"
    )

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

    X_clean = np.where(
        np.isfinite(X),
        X,
        0
    )

    X_scaled = scaler.transform(X_clean)
    scores = pca.transform(X_scaled)

    df["PC1"] = scores[:, 0]
    df["PC2"] = scores[:, 1]
    df["PC3"] = scores[:, 2]

    # =====================================================
    # 5. RECORDER-LEVEL PROCESSING
    # =====================================================

    for recorder, g in df.groupby(
        "recorder",
        sort=False
    ):

        g = g.sort_values("t").reset_index(drop=True)

        site = g["site"].iloc[0]

        durations = g["dur"].to_numpy(dtype=float)
        validity = g["valid"].to_numpy(dtype=bool)

        # Timestamp is converted to elapsed seconds.
        delta = (
            g["t"]
            .diff()
            .dt.total_seconds()
            .to_numpy()[1:]
        )

        continuity = np.zeros(len(g), dtype=bool)

        continuity[1:] = (
            validity[1:]
            & validity[:-1]
            & np.isfinite(delta)
            & (delta > 0)
            & (
                delta
                <= durations[:-1]
                + CONTINUITY_TOLERANCE
            )
        )

        segment_id = np.cumsum(~continuity)

        g["segment_id"] = segment_id

        # -------------------------------------------------
        # 6. EXTRACT CONTINUOUS SEGMENTS
        # -------------------------------------------------

        segment_data = []

        for sid in np.unique(segment_id):

            idx = np.where(
                (segment_id == sid) & validity
            )[0]

            if len(idx) < MIN_SEGMENT_LENGTH:
                continue

            segment = g.iloc[idx]

            segment_data.append({
                "segment_id": int(sid),
                "t": segment["t"].to_numpy(),
                "PC1": segment["PC1"].to_numpy(dtype=float),
                "PC2": segment["PC2"].to_numpy(dtype=float),
                "PC3": segment["PC3"].to_numpy(dtype=float),
            })

        # -------------------------------------------------
        # 7. ACF BEFORE / AFTER DETRENDING
        # -------------------------------------------------

        for feature in ["PC1", "PC2", "PC3"]:

            for lag in LAGS:

                raw_acf_values = []
                detrended_acf_values = []
                pair_counts = []

                for segment in segment_data:

                    values = segment[feature]

                    if len(values) <= lag + 2:
                        continue

                    residual = detrend_linear(values)

                    raw_value = acf(values, lag)
                    detrended_value = acf(residual, lag)

                    if np.isfinite(raw_value):
                        raw_acf_values.append(raw_value)

                    if np.isfinite(detrended_value):
                        detrended_acf_values.append(
                            detrended_value
                        )

                    pair_counts.append(
                        len(values) - lag
                    )

                acf_results.append({
                    "site": site,
                    "recorder": recorder,
                    "feature": feature,
                    "lag": lag,
                    "segments": len(raw_acf_values),

                    "raw_acf_median": (
                        float(np.median(raw_acf_values))
                        if raw_acf_values else np.nan
                    ),

                    "raw_acf_q25": (
                        float(np.quantile(raw_acf_values, 0.25))
                        if raw_acf_values else np.nan
                    ),

                    "raw_acf_q75": (
                        float(np.quantile(raw_acf_values, 0.75))
                        if raw_acf_values else np.nan
                    ),

                    "detrended_acf_median": (
                        float(np.median(detrended_acf_values))
                        if detrended_acf_values else np.nan
                    ),

                    "detrended_acf_q25": (
                        float(np.quantile(
                            detrended_acf_values, 0.25
                        ))
                        if detrended_acf_values else np.nan
                    ),

                    "detrended_acf_q75": (
                        float(np.quantile(
                            detrended_acf_values, 0.75
                        ))
                        if detrended_acf_values else np.nan
                    ),

                    "total_pairs": int(sum(pair_counts)),
                })

        # -------------------------------------------------
        # 8. INCREMENT DISTRIBUTIONS
        # -------------------------------------------------

        for feature in ["PC1", "PC2", "PC3"]:

            raw_increments = []
            detrended_increments = []

            for segment in segment_data:

                values = segment[feature]

                raw_increments.append(
                    np.diff(values)
                )

                residual = detrend_linear(values)

                detrended_increments.append(
                    np.diff(residual)
                )

            if not raw_increments:
                continue

            raw_increments = np.concatenate(raw_increments)

            detrended_increments = np.concatenate(
                detrended_increments
            )

            raw_summary = distribution_summary(
                raw_increments
            )

            detrended_summary = distribution_summary(
                detrended_increments
            )

            increment_results.append({
                "site": site,
                "recorder": recorder,
                "feature": feature,

                **{
                    f"raw_{k}": v
                    for k, v in raw_summary.items()
                },

                **{
                    f"detrended_{k}": v
                    for k, v in detrended_summary.items()
                },
            })

        # -------------------------------------------------
        # 9. ROLLING MEAN / VARIANCE
        # -------------------------------------------------

        recorder_rolling = []

        for segment in segment_data:

            values = segment["PC1"]

            if len(values) < ROLLING_WINDOW:
                continue

            series = pd.Series(values)

            rolling_mean = series.rolling(
                ROLLING_WINDOW,
                min_periods=ROLLING_WINDOW
            ).mean()

            rolling_std = series.rolling(
                ROLLING_WINDOW,
                min_periods=ROLLING_WINDOW
            ).std()

            valid_roll = rolling_mean.notna()

            if not valid_roll.any():
                continue

            roll = pd.DataFrame({
                "t": segment["t"],
                "segment_id": segment["segment_id"],
                "rolling_mean": rolling_mean,
                "rolling_std": rolling_std,
            })

            roll = roll.loc[valid_roll].copy()

            recorder_rolling.append(roll)

        if recorder_rolling:

            combined_roll = pd.concat(
                recorder_rolling,
                ignore_index=True
            )

            rolling_results.append({
                "site": site,
                "recorder": recorder,
                "rolling_windows": len(combined_roll),

                "rolling_mean_median": float(
                    combined_roll["rolling_mean"].median()
                ),

                "rolling_mean_q05": float(
                    combined_roll["rolling_mean"].quantile(0.05)
                ),

                "rolling_mean_q95": float(
                    combined_roll["rolling_mean"].quantile(0.95)
                ),

                "rolling_std_median": float(
                    combined_roll["rolling_std"].median()
                ),

                "rolling_std_q05": float(
                    combined_roll["rolling_std"].quantile(0.05)
                ),

                "rolling_std_q95": float(
                    combined_roll["rolling_std"].quantile(0.95)
                ),
            })

            step = max(
                1,
                len(combined_roll)
                // MAX_ROLLING_ROWS_PER_RECORDER
            )

            plot_roll = combined_roll.iloc[::step].copy()
            plot_roll["site"] = site
            plot_roll["recorder"] = recorder

            rolling_plot_data.append(plot_roll)

        # -------------------------------------------------
        # 10. CHANGE-POINT RECONNAISSANCE
        # -------------------------------------------------

        candidates = []

        for segment in segment_data:

            values = segment["PC1"]

            change_scores, positions = rolling_change_scores(
                values,
                CHANGE_WINDOW
            )

            if len(change_scores) == 0:
                continue

            top_idx = np.argsort(change_scores)[
                -TOP_CHANGE_CANDIDATES:
            ][::-1]

            times = segment["t"]

            for rank, j in enumerate(top_idx, 1):

                position = int(positions[j])

                candidates.append({
                    "site": site,
                    "recorder": recorder,
                    "segment_id": segment["segment_id"],
                    "rank_within_segment": rank,
                    "timestamp": times[position],
                    "change_score": float(change_scores[j]),
                    "pc1_at_candidate": float(values[position]),
                })

        if candidates:

            candidate_df = pd.DataFrame(candidates)

            candidate_df = candidate_df.sort_values(
                "change_score",
                ascending=False
            ).head(20)

            change_results.extend(
                candidate_df.to_dict("records")
            )

    del df, X, X_clean, X_scaled, scores, table
    gc.collect()

# =========================================================
# 11. SAVE OUTPUTS
# =========================================================

acf_df = pd.DataFrame(acf_results)
increment_df = pd.DataFrame(increment_results)
rolling_df = pd.DataFrame(rolling_results)
change_df = pd.DataFrame(change_results)

acf_df.to_csv(
    OUT / "segment_acf_summary.csv",
    index=False
)

increment_df.to_csv(
    OUT / "increment_distribution.csv",
    index=False
)

rolling_df.to_csv(
    OUT / "rolling_diagnostics.csv",
    index=False
)

change_df.to_csv(
    OUT / "changepoint_candidates.csv",
    index=False
)

if rolling_plot_data:

    rolling_plot_df = pd.concat(
        rolling_plot_data,
        ignore_index=True
    )

    rolling_plot_df.to_csv(
        OUT / "rolling_pc1_sample.csv",
        index=False
    )

else:
    rolling_plot_df = pd.DataFrame()

# =========================================================
# 12. PLOT ACF BEFORE / AFTER DETRENDING
# =========================================================

pc1_acf = acf_df[
    (acf_df["feature"] == "PC1")
    & (acf_df["lag"].isin(LAGS))
].copy()

if len(pc1_acf):

    labels = (
        pc1_acf["site"].astype(str)
        + " | "
        + pc1_acf["recorder"].astype(str).str.slice(0, 14)
        + " | lag "
        + pc1_acf["lag"].astype(str)
    )

    x = np.arange(len(pc1_acf))
    width = 0.38

    fig, ax = plt.subplots(figsize=(16, 7))

    ax.bar(
        x - width / 2,
        pc1_acf["raw_acf_median"],
        width,
        label="Raw ACF"
    )

    ax.bar(
        x + width / 2,
        pc1_acf["detrended_acf_median"],
        width,
        label="Detrended ACF"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(
        labels,
        rotation=90,
        fontsize=7
    )

    ax.set_ylabel("Median segment ACF")
    ax.set_title("PC1 ACF Before and After Linear Detrending")
    ax.axhline(0, linewidth=0.8)
    ax.legend()

    plt.tight_layout()
    plt.savefig(
        OUT / "01_acf_before_after.png",
        dpi=160
    )
    plt.close()

# =========================================================
# 13. PLOT INCREMENT DISTRIBUTIONS
# =========================================================

fig, ax = plt.subplots(figsize=(12, 6))

for _, row in increment_df[
    increment_df["feature"] == "PC1"
].iterrows():

    ax.scatter(
        row["raw_excess_kurtosis"],
        row["detrended_excess_kurtosis"],
        alpha=0.8
    )

    ax.annotate(
        row["recorder"].split("_")[0],
        (
            row["raw_excess_kurtosis"],
            row["detrended_excess_kurtosis"]
        ),
        fontsize=7
    )

ax.axhline(0, linewidth=0.8)
ax.axvline(0, linewidth=0.8)

ax.set_xlabel("Raw PC1 increment excess kurtosis")
ax.set_ylabel("Detrended PC1 increment excess kurtosis")
ax.set_title("PC1 Increment Tail Behavior")
ax.grid(alpha=0.2)

plt.tight_layout()
plt.savefig(
    OUT / "02_increment_distributions.png",
    dpi=160
)
plt.close()

# =========================================================
# 14. PLOT ROLLING PC1
# =========================================================

if len(rolling_plot_df):

    recorders = (
        rolling_plot_df.groupby("recorder")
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

        g = rolling_plot_df[
            rolling_plot_df["recorder"] == recorder
        ].sort_values("t")

        # Plot each continuous segment separately.
        for _, segment in g.groupby("segment_id"):

            ax.plot(
                segment["t"],
                segment["rolling_mean"],
                linewidth=0.8
            )

        ax.set_title(recorder)
        ax.set_ylabel("Rolling PC1 mean")
        ax.grid(alpha=0.2)

    plt.tight_layout()
    plt.savefig(
        OUT / "03_rolling_pc1.png",
        dpi=160
    )
    plt.close()

# =========================================================
# 15. PLOT CHANGE SCORES
# =========================================================

if len(change_df):

    plot_change = change_df.sort_values(
        "change_score",
        ascending=False
    ).head(40)

    labels = (
        plot_change["recorder"].astype(str).str.slice(0, 15)
        + " | "
        + plot_change["timestamp"].astype(str).str.slice(0, 16)
    )

    fig, ax = plt.subplots(figsize=(14, 8))

    ax.barh(
        np.arange(len(plot_change)),
        plot_change["change_score"]
    )

    ax.set_yticks(np.arange(len(plot_change)))
    ax.set_yticklabels(labels, fontsize=7)
    ax.invert_yaxis()

    ax.set_xlabel("Standardized adjacent-window mean shift")
    ax.set_title("Strongest PC1 Change-Point Candidates")

    plt.tight_layout()
    plt.savefig(
        OUT / "04_change_scores.png",
        dpi=160
    )
    plt.close()

# =========================================================
# 16. PRINT SUMMARIES
# =========================================================

print("\n" + "=" * 65)
print("PC1 ACF BEFORE / AFTER DETRENDING")
print("=" * 65)

print(
    pc1_acf[
        [
            "site",
            "recorder",
            "lag",
            "segments",
            "raw_acf_median",
            "detrended_acf_median",
            "raw_acf_q25",
            "raw_acf_q75",
            "detrended_acf_q25",
            "detrended_acf_q75",
        ]
    ].to_string(index=False)
)

print("\n" + "=" * 65)
print("PC1 INCREMENT DISTRIBUTIONS")
print("=" * 65)

print(
    increment_df[
        increment_df["feature"] == "PC1"
    ][
        [
            "site",
            "recorder",
            "raw_count",
            "raw_skew",
            "raw_excess_kurtosis",
            "raw_q01",
            "raw_q99",
            "detrended_excess_kurtosis",
            "detrended_q01",
            "detrended_q99",
        ]
    ].to_string(index=False)
)

print("\n" + "=" * 65)
print("ROLLING DIAGNOSTICS")
print("=" * 65)

if len(rolling_df):
    print(rolling_df.to_string(index=False))
else:
    print("No sufficiently long segments for rolling diagnostics.")

print("\n" + "=" * 65)
print("TOP CHANGE-POINT CANDIDATES")
print("=" * 65)

if len(change_df):
    print(
        change_df.sort_values(
            "change_score",
            ascending=False
        ).head(30).to_string(index=False)
    )
else:
    print("No candidates generated.")

print("\nSaved outputs to:", OUT)
