
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ROOT = Path.home() / "Projects" / "UnderwaterVesselProject"
DATA = ROOT / "outputs" / "eda"
OUT = ROOT / "outputs" / "pca"

OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA / "eda_sample.csv")

bands = sorted(
    [c for c in df.columns if c.startswith("TOL_")],
    key=lambda x: float(x.replace("TOL_", ""))
)

# Equal site weighting is already approximately achieved
# by the bounded per-site EDA sample.
X = df[bands].to_numpy(dtype=np.float64)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca = PCA()
scores = pca.fit_transform(X_scaled)

variance = pd.DataFrame({
    "component": np.arange(1, len(bands) + 1),
    "explained_variance_ratio": pca.explained_variance_ratio_,
    "cumulative_variance": np.cumsum(pca.explained_variance_ratio_),
})

variance.to_csv(OUT / "pooled_pca_variance.csv", index=False)

loadings = pd.DataFrame(
    pca.components_.T,
    index=bands,
    columns=[f"PC{i}" for i in range(1, len(bands) + 1)]
)

loadings.to_csv(OUT / "pooled_pca_loadings.csv")

# Site-specific PCA
site_results = []

for site in sorted(df["site"].unique()):
    subset = df.loc[df.site == site, bands].to_numpy(dtype=np.float64)

    standardized = StandardScaler().fit_transform(subset)
    model = PCA()
    model.fit(standardized)

    cumulative = np.cumsum(model.explained_variance_ratio_)

    site_results.append({
        "site": site,
        "PC1": model.explained_variance_ratio_[0],
        "PC2": model.explained_variance_ratio_[1],
        "PC3": model.explained_variance_ratio_[2],
        "components_80pct": int(np.searchsorted(cumulative, 0.80) + 1),
        "components_90pct": int(np.searchsorted(cumulative, 0.90) + 1),
        "components_95pct": int(np.searchsorted(cumulative, 0.95) + 1),
    })

pd.DataFrame(site_results).to_csv(
    OUT / "site_pca_summary.csv",
    index=False
)

print("\n=== POOLED PCA ===")
print(variance.to_string(index=False))

print("\n=== SITE-SPECIFIC PCA ===")
print(pd.DataFrame(site_results).to_string(index=False))
