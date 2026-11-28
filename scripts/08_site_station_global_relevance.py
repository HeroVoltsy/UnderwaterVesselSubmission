
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ROOT = Path.home() / "Projects" / "UnderwaterVesselProject"
DATA = ROOT / "outputs" / "eda"
PCA_DIR = ROOT / "outputs" / "pca"
OUT = PCA_DIR / "diagnostics"

OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA / "eda_sample.csv")

bands = sorted(
    [c for c in df.columns if c.startswith("TOL_")],
    key=lambda x: float(x.replace("TOL_", ""))
)

X = df[bands].to_numpy(dtype=np.float64)
X_scaled = StandardScaler().fit_transform(X)

model = PCA(n_components=5)
scores = model.fit_transform(X_scaled)

# Loadings
loadings = pd.DataFrame(
    model.components_.T,
    index=bands,
    columns=["PC1", "PC2", "PC3", "PC4", "PC5"]
)

loadings.to_csv(OUT / "pca_loadings.csv")

# Scores
score_df = pd.DataFrame(
    scores,
    columns=["PC1", "PC2", "PC3", "PC4", "PC5"]
)
score_df["site"] = df["site"].values

score_df.to_csv(OUT / "pca_scores.csv", index=False)

# Component loadings plot
fig, axes = plt.subplots(3, 1, figsize=(14, 11))

for i, ax in enumerate(axes):
    col = f"PC{i + 1}"
    ax.plot(
        np.arange(len(bands)),
        loadings[col],
        marker="o"
    )
    ax.axhline(0, linewidth=0.8)
    ax.set_title(f"{col} Frequency Loadings")
    ax.set_xticks(np.arange(len(bands)))
    ax.set_xticklabels(
        [b.replace("TOL_", "") for b in bands],
        rotation=65
    )
    ax.set_ylabel("Loading")
    ax.grid(alpha=0.25)

fig.tight_layout()
fig.savefig(OUT / "pca_loadings.png", dpi=180)
plt.close(fig)

# PC1 vs PC2 by site
fig, ax = plt.subplots(figsize=(12, 8))

for site in sorted(score_df["site"].unique()):
    subset = score_df[score_df.site == site]

    ax.scatter(
        subset["PC1"],
        subset["PC2"],
        label=site,
        alpha=0.3,
        s=8
    )

ax.set_xlabel("PC1")
ax.set_ylabel("PC2")
ax.set_title("PCA Score Distribution by Monitoring Site")
ax.legend(fontsize=8)
ax.grid(alpha=0.2)

fig.tight_layout()
fig.savefig(OUT / "pca_site_separation.png", dpi=180)
plt.close(fig)

# Numerical site separation summary
summary = score_df.groupby("site")[
    ["PC1", "PC2", "PC3"]
].agg(["mean", "std", "median"])

summary.to_csv(OUT / "pca_site_score_summary.csv")

print("PCA DIAGNOSTICS COMPLETE")
print("\n=== EXPLAINED VARIANCE ===")
print(model.explained_variance_ratio_)
print("\n=== SITE SCORE SUMMARY ===")
print(summary.round(4))
print(f"\nOutputs: {OUT}")
