
from pathlib import Path
import re

import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)
from sklearn.preprocessing import StandardScaler


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ROOT = Path.home() / "Projects" / "UnderwaterVesselProject"
INPUT = ROOT / "outputs" / "eda" / "eda_sample.csv"
OUTPUT = ROOT / "outputs" / "clustering"

SEED = 42
K_VALUES = range(2, 13)

TRAIN_PER_SITE = 2500
EVAL_PER_SITE = 500

N_INIT = 10
MAX_ITER = 300


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT)

if "site" not in df.columns:
    raise ValueError("Missing required 'site' column.")

freq_cols = [
    c for c in df.columns
    if re.search(r"TOL_[0-9.]+", c)
]

freq_cols.sort(
    key=lambda c: float(re.search(r"TOL_([0-9.]+)", c).group(1))
)

if len(freq_cols) != 25:
    raise ValueError(f"Expected 25 frequency bands, found {len(freq_cols)}.")

df = df.dropna(subset=["site"] + freq_cols).reset_index(drop=True)

X = df[freq_cols].to_numpy(dtype=np.float32)
sites = df["site"].to_numpy()

print("=" * 65)
print("K-MEANS ACOUSTIC REGIME DISCOVERY")
print("=" * 65)
print(f"Observations: {len(df):,}")
print(f"Frequency features: {len(freq_cols)}")
print(f"Sites: {df['site'].nunique()}")


# --------------------------------------------------
# SITE-BALANCED TRAIN / EVALUATION SAMPLE
# --------------------------------------------------

rng = np.random.default_rng(SEED)

train_positions = []
eval_positions = []

for site in sorted(df["site"].unique()):
    positions = np.flatnonzero(sites == site)
    positions = rng.permutation(positions)

    n_train = min(TRAIN_PER_SITE, int(len(positions) * 0.70))
    n_eval = min(EVAL_PER_SITE, len(positions) - n_train)

    train_positions.extend(positions[:n_train])
    eval_positions.extend(positions[n_train:n_train + n_eval])

train_positions = np.asarray(train_positions)
eval_positions = np.asarray(eval_positions)

X_train_raw = X[train_positions]
X_eval_raw = X[eval_positions]

print(f"Training observations: {len(train_positions):,}")
print(f"Evaluation observations: {len(eval_positions):,}")


# --------------------------------------------------
# STANDARDIZATION
# --------------------------------------------------

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train_raw)
X_eval_scaled = scaler.transform(X_eval_raw)
X_all_scaled = scaler.transform(X)


# --------------------------------------------------
# PCA REPRESENTATIONS
# --------------------------------------------------

pca = PCA(n_components=5, random_state=SEED)

X_train_pca = pca.fit_transform(X_train_scaled)
X_eval_pca = pca.transform(X_eval_scaled)
X_all_pca = pca.transform(X_all_scaled)

representations = {
    "raw_25": (
        X_train_scaled,
        X_eval_scaled,
        X_all_scaled,
    ),
    "pca_3": (
        X_train_pca[:, :3],
        X_eval_pca[:, :3],
        X_all_pca[:, :3],
    ),
    "pca_5": (
        X_train_pca[:, :5],
        X_eval_pca[:, :5],
        X_all_pca[:, :5],
    ),
}

print("\nPCA variance retained:")
print(f"3 components: {pca.explained_variance_ratio_[:3].sum():.4f}")
print(f"5 components: {pca.explained_variance_ratio_[:5].sum():.4f}")


# --------------------------------------------------
# K-MEANS EXPERIMENTS
# --------------------------------------------------

metrics = []
site_composition = []
cluster_sizes = []
best_models = {}

for representation, arrays in representations.items():

    X_train_rep, X_eval_rep, X_all_rep = arrays

    print(f"\n{'=' * 65}")
    print(f"REPRESENTATION: {representation}")
    print("=" * 65)

    for k in K_VALUES:

        model = KMeans(
            n_clusters=k,
            random_state=SEED,
            n_init=N_INIT,
            max_iter=MAX_ITER,
        )

        model.fit(X_train_rep)

        eval_labels = model.predict(X_eval_rep)
        all_labels = model.predict(X_all_rep)

        silhouette = silhouette_score(
            X_eval_rep,
            eval_labels,
            sample_size=min(3000, len(eval_labels)),
            random_state=SEED,
        )

        db_score = davies_bouldin_score(
            X_eval_rep,
            eval_labels,
        )

        ch_score = calinski_harabasz_score(
            X_eval_rep,
            eval_labels,
        )

        metrics.append({
            "representation": representation,
            "k": k,
            "silhouette": silhouette,
            "davies_bouldin": db_score,
            "calinski_harabasz": ch_score,
        })

        # Full-sample cluster composition by site
        composition = pd.crosstab(
            sites,
            all_labels,
            normalize="index",
        )

        for site in composition.index:
            for cluster in composition.columns:
                site_composition.append({
                    "representation": representation,
                    "k": k,
                    "site": site,
                    "cluster": int(cluster),
                    "site_proportion": composition.loc[site, cluster],
                })

        # Cluster sizes
        counts = pd.Series(all_labels).value_counts().sort_index()

        for cluster, count in counts.items():
            cluster_sizes.append({
                "representation": representation,
                "k": k,
                "cluster": int(cluster),
                "count": int(count),
                "proportion": float(count / len(all_labels)),
            })

        print(
            f"K={k:2d} | "
            f"Silhouette={silhouette:.4f} | "
            f"DB={db_score:.4f} | "
            f"CH={ch_score:.2f}"
        )

        # Keep the highest-silhouette model for each representation
        current = best_models.get(representation)

        if current is None or silhouette > current["silhouette"]:
            best_models[representation] = {
                "model": model,
                "silhouette": silhouette,
                "k": k,
            }


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

metrics_df = pd.DataFrame(metrics)

composition_df = pd.DataFrame(site_composition)
sizes_df = pd.DataFrame(cluster_sizes)

metrics_df.to_csv(
    OUTPUT / "kmeans_metrics.csv",
    index=False,
)

composition_df.to_csv(
    OUTPUT / "kmeans_site_composition.csv",
    index=False,
)

sizes_df.to_csv(
    OUTPUT / "kmeans_cluster_sizes.csv",
    index=False,
)


# --------------------------------------------------
# SAVE BEST-SILHOUETTE ASSIGNMENTS
# --------------------------------------------------

for representation, result in best_models.items():

    X_train_rep, X_eval_rep, X_all_rep = representations[representation]

    labels = result["model"].predict(X_all_rep)

    predictions = pd.DataFrame({
        "site": sites,
        "cluster": labels,
    })

    predictions.to_csv(
        OUTPUT / f"assignments_{representation}.csv",
        index=False,
    )


# --------------------------------------------------
# FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 65)
print("BEST SILHOUETTE RESULT PER REPRESENTATION")
print("=" * 65)

best_rows = (
    metrics_df.sort_values("silhouette", ascending=False)
    .groupby("representation")
    .head(1)
    .sort_values("representation")
)

print(best_rows.to_string(index=False))

print("\nOutputs saved to:")
print(OUTPUT)
